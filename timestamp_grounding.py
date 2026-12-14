"""Configurable sub-second dialogue and sound timestamp grounding for Gemini multimodal nodes.

Provides three deterministic grounding mechanisms with explicit user-configurable controls:
1. Pure PyTorch/SciPy 10ms-hop speech-band (85-3600 Hz) and broadband sound-transient onset anchors.
2. Placement-configurable visual frame timecode + 1.0s sliding audio-envelope playhead HUD.
3. Official GenerateContent `gemini-transcribe-1` (`AudioTranscriptionConfig(word_timestamp=True)`) word-offset parsing.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any

import cv2
import numpy as np
import scipy.ndimage
import scipy.signal
import torch
from google.genai import types

VIDEO_GROUNDING_MODES = (
    "none",
    "dsp_timeline",
    "visual_hud",
    "hybrid_hud_and_dsp",
    "hybrid_hud_dsp_and_asr",
)

AUDIO_GROUNDING_MODES = (
    "none",
    "dsp_timeline",
    "asr_word_timestamps",
    "dsp_and_asr",
)

HUD_PLACEMENT_MODES = (
    "top_letterbox",
    "bottom_letterbox",
    "top_overlay",
    "bottom_overlay",
)

CLOCK_ORIGIN_MODES = (
    "source_media",
    "padded_container",
)

_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "MALFORMED_FUNCTION_CALL",
    "OTHER",
})


def normalize_video_grounding_mode(mode: Any) -> str:
    val = str(mode or "none").strip().lower()
    return val if val in VIDEO_GROUNDING_MODES else "none"


def normalize_audio_grounding_mode(mode: Any) -> str:
    val = str(mode or "none").strip().lower()
    return val if val in AUDIO_GROUNDING_MODES else "none"


def normalize_hud_placement(placement: Any) -> str:
    val = str(placement or "top_letterbox").strip().lower()
    return val if val in HUD_PLACEMENT_MODES else "top_letterbox"


def normalize_clock_origin(origin: Any) -> str:
    val = str(origin or "source_media").strip().lower()
    return val if val in CLOCK_ORIGIN_MODES else "source_media"


def video_mode_uses_hud(mode: str) -> bool:
    return normalize_video_grounding_mode(mode) in (
        "visual_hud",
        "hybrid_hud_and_dsp",
        "hybrid_hud_dsp_and_asr",
    )


def video_mode_uses_dsp(mode: str) -> bool:
    return normalize_video_grounding_mode(mode) in (
        "dsp_timeline",
        "hybrid_hud_and_dsp",
        "hybrid_hud_dsp_and_asr",
    )


def video_mode_uses_asr(mode: str) -> bool:
    return normalize_video_grounding_mode(mode) == "hybrid_hud_dsp_and_asr"


def audio_mode_uses_dsp(mode: str) -> bool:
    return normalize_audio_grounding_mode(mode) in ("dsp_timeline", "dsp_and_asr")


def audio_mode_uses_asr(mode: str) -> bool:
    return normalize_audio_grounding_mode(mode) in ("asr_word_timestamps", "dsp_and_asr")


def effective_video_grounding_params(cfg: dict[str, Any] | None, *, is_active: bool = True) -> tuple[Any, ...]:
    """Return canonical tuple of active video grounding parameters so inactive settings never bust caches."""
    if not is_active or not isinstance(cfg, dict):
        return ("none",)
    mode = normalize_video_grounding_mode(cfg.get("timestamp_grounding", "none"))
    if mode == "none":
        return ("none",)
    pad_on = bool(cfg.get("pad_at_start", False))
    clock_orig = normalize_clock_origin(cfg.get("clock_origin", "source_media")) if pad_on else "source_media"
    parts: list[Any] = [mode, clock_orig]
    if video_mode_uses_hud(mode):
        parts.append(normalize_hud_placement(cfg.get("hud_placement", "top_letterbox")))
        parts.append(bool(cfg.get("hud_downsample_to_fps", True)) if not pad_on else False)
    if video_mode_uses_dsp(mode):
        parts.extend([
            round(float(cfg.get("speech_snr_db", 10.0)), 3),
            int(cfg.get("speech_merge_gap_ms", 120)),
            round(float(cfg.get("transient_prominence", 4.0)), 3),
            int(cfg.get("transient_min_gap_ms", 40)),
            max(0, int(cfg.get("max_events_per_min", 0))),
        ])
    if video_mode_uses_asr(mode):
        parts.append(bool(cfg.get("asr_diarization", False)))
    return tuple(parts)


def effective_audio_grounding_params(cfg: dict[str, Any] | None, *, is_active: bool = True) -> tuple[Any, ...]:
    """Return canonical tuple of active audio grounding parameters so inactive settings never bust caches."""
    if not is_active or not isinstance(cfg, dict):
        return ("none",)
    mode = normalize_audio_grounding_mode(cfg.get("timestamp_grounding", "none"))
    if mode == "none":
        return ("none",)
    parts: list[Any] = [mode]
    if audio_mode_uses_dsp(mode):
        parts.extend([
            round(float(cfg.get("speech_snr_db", 10.0)), 3),
            int(cfg.get("speech_merge_gap_ms", 120)),
            round(float(cfg.get("transient_prominence", 4.0)), 3),
            int(cfg.get("transient_min_gap_ms", 40)),
            max(0, int(cfg.get("max_events_per_min", 0))),
        ])
    if audio_mode_uses_asr(mode):
        parts.append(bool(cfg.get("asr_diarization", False)))
    return tuple(parts)


def downsample_waveform_mono_16k(waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, int]:
    """Convert `[C, N]` or `[B, C, N]` audio waveform into a sanitized `[1, N_16k]` 16 kHz mono float32 tensor.

    Used for compact `gemini-transcribe-1` FLAC serialization (~6x smaller than 48 kHz stereo).
    Preserves energy under out-of-phase stereo by choosing the dominant phase-aligned channel sum
    when L+R destructive cancellation is detected.
    """
    wave = waveform.detach().cpu().to(torch.float32)
    if wave.ndim == 3:
        wave = wave[0]
    elif wave.ndim == 1:
        wave = wave.unsqueeze(0)
    wave = torch.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    wave = wave - wave.mean(dim=-1, keepdim=True)
    if wave.shape[0] > 1:
        mean_mix = wave.mean(dim=0)
        incoherent_rms = float(torch.sqrt(torch.mean(wave * wave)).item())
        mix_rms = float(torch.sqrt(torch.mean(mean_mix * mean_mix)).item())
        if incoherent_rms > 1e-5 and mix_rms < 0.25 * incoherent_rms:
            # Out-of-phase channels (e.g. R = -L): select highest-RMS channel rather than canceling speech to 0
            ch_idx = int(torch.argmax(torch.mean(wave * wave, dim=-1)).item())
            mono = wave[ch_idx]
        else:
            mono = mean_mix
    else:
        mono = wave[0]

    sr_in = max(1, int(sample_rate))
    target_sr = 16000
    if sr_in != target_sr and mono.numel() >= 8:
        frac = Fraction(target_sr, sr_in).limit_denominator(256)
        resampled_np = scipy.signal.resample_poly(mono.numpy(), frac.numerator, frac.denominator).astype(np.float32)
        mono = torch.from_numpy(resampled_np).clamp(-1.0, 1.0)
        return mono.unsqueeze(0), target_sr
    return mono.unsqueeze(0), sr_in


def extract_acoustic_anchors(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    time_offset_sec: float = 0.0,
    speech_snr_db: float = 10.0,
    speech_merge_gap_ms: int = 120,
    transient_prominence: float = 4.0,
    transient_min_gap_ms: int = 40,
    max_events_per_min: int = 0,
) -> dict[str, Any]:
    """Extract 10ms-hop speech-band (85-3600 Hz) intervals and broadband sound transients.

    Invariants protected:
    - `nan_to_num` + per-channel DC removal + incoherent multi-channel STFT power (`R = -L` safe).
    - Bounded rational `Fraction(16000, sr).limit_denominator(256)` resampling prevents coprime FIR hangs.
    - Sliding 3.0s local 15th-percentile background floor clamped `<= global_P99 - 28 dB` prevents both
      `>85%`-duty continuous speech self-masking and post-explosion quiet whisper erasure.
    - Spectral flatness + front-loaded attack-decay shape rejects reverberant gunshots/impacts from `S:`.
    - Pre-frame zero padding detects `t = 0.000s` opening hits; Nyquist-scaled subbands support 4-8 kHz audio.
    - `max_events_per_min == 0` emits all detected events without silent truncation.
    """
    wave = waveform.detach().cpu().to(torch.float32)
    if wave.ndim == 3:
        wave = wave[0]
    elif wave.ndim == 1:
        wave = wave.unsqueeze(0)
    sr_in = int(sample_rate) if sample_rate is not None else 0
    if wave.ndim != 2 or wave.shape[0] < 1 or wave.shape[1] < 32 or sr_in <= 0:
        return {"duration_sec": 0.0, "onsets_sec": [], "speech_intervals_sec": [], "transients_sec": []}

    wave = torch.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    if wave.shape[0] > 4:
        wave = wave[:4]
    wave = wave - wave.mean(dim=-1, keepdim=True)
    duration_sec = float(wave.shape[1]) / float(sr_in)

    peak_amp = float(torch.amax(torch.abs(wave)).item())
    rms_amp = float(torch.sqrt(torch.mean(wave * wave)).item())
    if peak_amp < 1e-4 or rms_amp < 2e-5:
        return {"duration_sec": duration_sec, "onsets_sec": [], "speech_intervals_sec": [], "transients_sec": []}

    sr_dsp = 16000
    ch_list: list[np.ndarray] = []
    if sr_in != sr_dsp:
        frac = Fraction(sr_dsp, sr_in).limit_denominator(256)
        eff_sr = sr_in * frac.numerator / float(frac.denominator)
        for ch_i in range(wave.shape[0]):
            ch_list.append(
                scipy.signal.resample_poly(wave[ch_i].numpy(), frac.numerator, frac.denominator).astype(np.float32)
            )
    else:
        eff_sr = float(sr_dsp)
        for ch_i in range(wave.shape[0]):
            ch_list.append(wave[ch_i].numpy().astype(np.float32))

    n_samples = ch_list[0].shape[0]
    if n_samples < 64:
        return {"duration_sec": duration_sec, "onsets_sec": [], "speech_intervals_sec": [], "transients_sec": []}

    eff_nyquist = min(0.5 * eff_sr, 0.5 * float(sr_in))
    hi_voice_hz = min(3600.0, max(400.0, 0.88 * eff_nyquist))
    lo_voice_hz = min(85.0, 0.25 * hi_voice_hz)
    sos_voice = scipy.signal.butter(
        4, [lo_voice_hz, hi_voice_hz], btype="bandpass", fs=eff_sr, output="sos"
    )
    voice_list = [scipy.signal.sosfiltfilt(sos_voice, ch).astype(np.float32) for ch in ch_list]

    n_ch = len(ch_list)
    stacked = torch.from_numpy(np.stack(ch_list + voice_list, axis=0))
    n_fft, win_length, hop_length = 512, 320, 160
    hop_sec = hop_length / eff_sr
    window = torch.hann_window(win_length, periodic=True, dtype=torch.float32)
    spec = torch.stft(
        stacked,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    # Incoherent RMS magnitude across channels prevents R = -L phase cancellation
    mag_full_ch = spec[:n_ch, 2:, :].abs()
    mag_voice_ch = spec[n_ch:, :, :].abs()
    mag_full = torch.sqrt(torch.mean(mag_full_ch * mag_full_ch, dim=0))
    mag_voice = torch.sqrt(torch.mean(mag_voice_ch * mag_voice_ch, dim=0))
    n_frames = int(mag_full.shape[1])
    if n_frames == 0:
        return {"duration_sec": duration_sec, "onsets_sec": [], "speech_intervals_sec": [], "transients_sec": []}

    freqs_full = np.linspace(2 * (eff_sr / n_fft), 0.5 * eff_sr, mag_full.shape[0], dtype=np.float32)
    valid_freq_mask = freqs_full <= max(300.0, 0.96 * eff_nyquist)
    mag_valid = mag_full[torch.from_numpy(valid_freq_mask), :]
    if mag_valid.shape[0] < 4:
        mag_valid = mag_full

    mean_mag = float(mag_valid.mean().clamp(min=1e-7).item())
    log_mag = torch.log1p(10.0 * (mag_valid / mean_mag))
    # Prepend silent pre-frame so t = 0.000s opening hits produce full positive spectral flux at frame 0
    diff = torch.zeros_like(log_mag)
    diff[:, 0] = log_mag[:, 0]
    if n_frames > 1:
        diff[:, 1:] = torch.clamp(log_mag[:, 1:] - log_mag[:, :-1], min=0.0)
    flux_np = diff.mean(dim=0).numpy()

    n_sub = min(16, max(2, int(mag_valid.shape[0] // 4)))
    bins_per_sub = max(1, mag_valid.shape[0] // n_sub)
    eff_n_sub = max(1, (min(mag_valid.shape[0], n_sub * bins_per_sub)) // bins_per_sub)
    sub_flux = diff[: eff_n_sub * bins_per_sub, :].reshape(eff_n_sub, bins_per_sub, n_frames).mean(dim=1).numpy()

    med_win = min(101, max(3, (n_frames // 2) * 2 + 1))
    # Zero-anchored boundary reflection so frame-0 spike is not subtracted out by its own nearest neighbor
    padded_flux = np.concatenate([np.zeros(med_win // 2, dtype=np.float32), flux_np])
    med_flux_full = scipy.ndimage.median_filter(padded_flux, size=med_win, mode="nearest")
    med_flux = med_flux_full[med_win // 2 : med_win // 2 + n_frames]
    onset_env = np.maximum(0.0, flux_np - med_flux)

    bg_cut = np.percentile(onset_env, 75)
    bg_vals = onset_env[onset_env <= bg_cut]
    bg_mean = float(bg_vals.mean()) if bg_vals.size else 0.0
    bg_std = float(bg_vals.std()) if bg_vals.size else 0.0
    p99_onset = float(np.percentile(onset_env, 99))
    prom_mult = max(1.0, float(transient_prominence))
    thresh_onset = max(bg_mean + prom_mult * bg_std, 0.06 * p99_onset, 0.08)

    p_full_np = (mag_valid * mag_valid).sum(dim=0).numpy()
    p_voice_np = (mag_voice * mag_voice).sum(dim=0).numpy()
    bg_p_full = float(np.percentile(p_full_np, 20))

    # Formant band (300-3600 Hz) power rejects continuous 80-200 Hz bass score while full voice band (85-3600 Hz) keeps low F0
    freqs_voice = np.linspace(0.0, 0.5 * eff_sr, mag_voice.shape[0], dtype=np.float32)
    formant_mask = (freqs_voice >= 280.0) & (freqs_voice <= hi_voice_hz)
    if np.any(formant_mask):
        mag_formant = mag_voice[torch.from_numpy(formant_mask), :]
        p_formant_np = (mag_formant * mag_formant).sum(dim=0).numpy()
    else:
        p_formant_np = p_voice_np

    # Spectral flatness in 300-4000 Hz for transient-decay vs speech separation
    mid_mask = (freqs_full >= 280.0) & (freqs_full <= min(4000.0, 0.96 * eff_nyquist))
    mag_mid_np = np.maximum(mag_full[torch.from_numpy(mid_mask), :].numpy(), 1e-10)
    if mag_mid_np.shape[0] >= 4:
        geo_mean = np.exp(np.mean(np.log(mag_mid_np), axis=0))
        arith_mean = np.mean(mag_mid_np, axis=0)
        flatness_np = geo_mean / np.maximum(arith_mean, 1e-10)
    else:
        flatness_np = np.zeros(n_frames, dtype=np.float32)

    def _compute_band_snr(p_band: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        ref_val = max(float(np.percentile(p_band, 99)), 1e-10)
        db_b = 10.0 * np.log10(np.maximum(p_band, 1e-15))
        db_top = 10.0 * math.log10(ref_val)
        w_bg = min(301, max(15, (n_frames // 2) * 2 + 1))
        loc_p15 = scipy.ndimage.percentile_filter(db_b, percentile=15, size=w_bg, mode="nearest")
        loc_floor = np.clip(loc_p15, max(db_top - 68.0, -80.0), db_top - 28.0)
        return db_b - loc_floor, db_b, db_top

    snr_full_voice, db_voice, db_p99 = _compute_band_snr(p_voice_np)
    snr_formant, db_formant, db_formant_p99 = _compute_band_snr(p_formant_np)
    use_formant_lead = float((p_voice_np.max() + 1e-12) / (p_formant_np.max() + 1e-12)) > 4.0 and float(np.percentile(p_voice_np, 20)) > 10.0 * float(np.percentile(p_formant_np, 20) + 1e-12)
    p_edge_np = p_formant_np if use_formant_lead else p_voice_np
    # Speech requires formant-band (280-3600 Hz) activity so a sub-250 Hz bass drone never triggers false speech,
    # while 85-3600 Hz preserves low-male F0 onset timing when sub-bass drone is absent.
    snr_voice = snr_formant if use_formant_lead else np.minimum(np.maximum(snr_full_voice, snr_formant), snr_formant + 6.0)

    snr_req = max(3.0, float(speech_snr_db))
    sustain_req = max(2.0, 0.55 * snr_req)
    formant_audible = (db_formant >= max(db_formant_p99 - 52.0, -70.0)) & (snr_formant >= max(1.5, 0.45 * snr_req))
    low_mask = (snr_voice >= sustain_req) & formant_audible

    raw_segs: list[list[int]] = []
    idx = 0
    while idx < n_frames:
        if low_mask[idx]:
            j = idx
            while j + 1 < n_frames and low_mask[j + 1]:
                j += 1
            seg_len = j - idx + 1
            if seg_len >= 4 and float(snr_voice[idx : j + 1].max()) >= snr_req:
                # Reject reverberant broadband impacts (gunshot/explosion): noise-like flatness + front-loaded decay
                seg_p = p_voice_np[idx : j + 1]
                peak_rel = int(np.argmax(seg_p))
                med_flat = float(np.median(flatness_np[idx : j + 1]))
                front_end = min(seg_len, 7)
                front_ratio = float(seg_p[:front_end].sum()) / max(float(seg_p.sum()), 1e-12)
                tail_monotonic = True
                if seg_len >= 8:
                    first_half = float(seg_p[: seg_len // 2].mean())
                    second_half = float(seg_p[seg_len // 2 :].mean())
                    tail_monotonic = second_half < 0.35 * first_half
                is_impulsive_decay = (
                    med_flat > 0.50
                    and peak_rel <= 4
                    and front_ratio >= 0.58
                    and tail_monotonic
                )
                if not is_impulsive_decay:
                    raw_segs.append([idx, j])
            idx = j + 1
        else:
            idx += 1

    gap_frames = max(0, int(round(float(speech_merge_gap_ms) / (hop_sec * 1000.0))))
    merged_segs: list[list[int]] = []
    for s_i, e_i in raw_segs:
        if merged_segs and (s_i - merged_segs[-1][1] - 1) <= gap_frames:
            merged_segs[-1][1] = e_i
        else:
            merged_segs.append([s_i, e_i])
    # Keep short words >= 60 ms (6 frames)
    min_word_frames = max(3, int(round(0.060 / hop_sec)))
    merged_segs = [seg for seg in merged_segs if (seg[1] - seg[0] + 1) >= min_word_frames]

    if int(max_events_per_min) > 0 and len(merged_segs) > 0:
        cap_sp = max(1, int(math.ceil(max(duration_sec / 60.0, 1.0 / 60.0) * int(max_events_per_min))))
        if len(merged_segs) > cap_sp:
            scored = sorted(
                merged_segs,
                key=lambda sg: float(p_voice_np[sg[0] : sg[1] + 1].sum()),
                reverse=True,
            )[:cap_sp]
            merged_segs = sorted(scored, key=lambda sg: sg[0])

    speech_mask = np.zeros(n_frames, dtype=bool)
    speech_intervals: list[tuple[float, float]] = []
    min_t = min(0.0, time_offset_sec)
    max_t = duration_sec + max(0.0, time_offset_sec)
    for s_i, e_i in merged_segs:
        p_on_ref = float(np.percentile(p_edge_np[s_i : min(e_i + 1, s_i + 8)], 75))
        while s_i < e_i and p_edge_np[s_i] < 0.12 * p_on_ref:
            s_i += 1
        p_off_ref = float(np.percentile(p_edge_np[max(s_i, e_i - 7) : e_i + 1], 75))
        while e_i > s_i and p_edge_np[e_i] < 0.12 * p_off_ref:
            e_i -= 1
        speech_mask[max(0, s_i - 1) : min(n_frames, e_i + 2)] = True

        target_on = 0.50 * max(float(p_edge_np[s_i]), min(float(p_edge_np[min(e_i, s_i + 1)]), p_on_ref))
        if s_i > 0 and p_edge_np[s_i] >= target_on > p_edge_np[s_i - 1]:
            frac_on = (target_on - float(p_edge_np[s_i - 1])) / max(float(p_edge_np[s_i] - p_edge_np[s_i - 1]), 1e-12)
            t_start = (s_i - 1 + frac_on) * hop_sec
        elif s_i < e_i and p_edge_np[s_i] < target_on <= p_edge_np[s_i + 1]:
            frac_on = (target_on - float(p_edge_np[s_i])) / max(float(p_edge_np[s_i + 1] - p_edge_np[s_i]), 1e-12)
            t_start = (s_i + frac_on) * hop_sec
        else:
            t_start = s_i * hop_sec

        target_off = 0.50 * max(float(p_edge_np[e_i]), min(float(p_edge_np[max(s_i, e_i - 1)]), p_off_ref))
        if e_i + 1 < n_frames and p_edge_np[e_i] >= target_off > p_edge_np[e_i + 1]:
            frac_off = (float(p_edge_np[e_i]) - target_off) / max(float(p_edge_np[e_i] - p_edge_np[e_i + 1]), 1e-12)
            t_end = (e_i + frac_off) * hop_sec
        elif e_i > s_i and p_edge_np[e_i] < target_off <= p_edge_np[e_i - 1]:
            frac_off = (float(p_edge_np[e_i - 1]) - target_off) / max(float(p_edge_np[e_i - 1] - p_edge_np[e_i]), 1e-12)
            t_end = (e_i - 1 + frac_off) * hop_sec
        else:
            t_end = e_i * hop_sec

        t_start = max(min_t, min(max_t, round(t_start + time_offset_sec, 3)))
        t_end = max(t_start, min(max_t, round(t_end + time_offset_sec, 3)))
        speech_intervals.append((t_start, t_end))

    min_dist_frames = max(1, int(round(float(transient_min_gap_ms) / (hop_sec * 1000.0))))
    peaks_arr, _ = scipy.signal.find_peaks(onset_env, height=thresh_onset, distance=min_dist_frames)
    peak_list = [int(p) for p in peaks_arr]
    # Check boundary index 0 explicitly so t = 0.000s..0.005s hits are never dropped by find_peaks
    if n_frames >= 2 and float(onset_env[0]) >= thresh_onset and float(onset_env[0]) >= float(onset_env[1]):
        if not peak_list or peak_list[0] >= min_dist_frames:
            peak_list.insert(0, 0)
        elif float(onset_env[0]) > float(onset_env[peak_list[0]]):
            peak_list[0] = 0

    min_broadband_subs = max(2, int(round(0.375 * eff_n_sub)))
    strong_broadband_subs = max(2, int(round(0.65 * eff_n_sub)))
    onsets_sec: list[float] = []
    transient_candidates: list[tuple[float, float]] = []

    for pk in peak_list:
        lo = max(0, pk - 1)
        hi = min(n_frames - 1, pk + 2)
        p_star = lo + int(np.argmax(p_full_np[lo : hi + 1]))
        p_ex_peak = max(0.0, float(p_full_np[p_star]) - bg_p_full)
        p_before = float(np.median(p_full_np[max(0, pk - 5) : max(1, pk - 1)])) if pk >= 2 else max(bg_p_full, 1e-9)

        left2 = max(0.0, float(p_full_np[p_star - 2]) - bg_p_full) if p_star >= 2 else 0.0
        right2 = max(0.0, float(p_full_np[p_star + 2]) - bg_p_full) if p_star + 2 < n_frames else 0.0
        if p_ex_peak > 0.0 and max(left2, right2) < 0.08 * p_ex_peak:
            a_l = math.sqrt(max(0.0, float(p_full_np[p_star - 1]) - bg_p_full)) if p_star >= 1 else 0.0
            a_c = math.sqrt(p_ex_peak)
            a_r = math.sqrt(max(0.0, float(p_full_np[p_star + 1]) - bg_p_full)) if p_star + 1 < n_frames else 0.0
            denom = a_l + a_c + a_r
            delta = (a_r - a_l) / denom if denom > 1e-12 else 0.0
            t_ev = max(0.0, (p_star + max(-0.5, min(0.5, delta))) * hop_sec)
        else:
            target_p = bg_p_full + 0.45 * p_ex_peak
            k = p_star
            while k > max(0, pk - 1) and p_full_np[k - 1] >= target_p:
                k -= 1
            if k > 0 and p_full_np[k] >= target_p > p_full_np[k - 1]:
                frac = (target_p - float(p_full_np[k - 1])) / max(float(p_full_np[k] - p_full_np[k - 1]), 1e-12)
                t_ev = (k - 1 + frac) * hop_sec
            else:
                t_ev = pk * hop_sec

        t_ev = max(min_t, min(max_t, round(t_ev + time_offset_sec, 3)))
        onsets_sec.append(t_ev)

        sub_col = sub_flux[:, pk]
        sub_mean = float(sub_col.mean())
        active_subs = int(np.sum(sub_col >= max(0.25 * sub_mean, 0.03)))
        jump_ratio = (float(p_full_np[p_star]) + 1e-9) / (p_before + 1e-9)

        in_speech = bool(speech_mask[pk])
        # Distinguish genuine broadband SFX near/inside speech from voiced consonant onsets via spectral flatness
        pk_flat = float(flatness_np[p_star])
        is_non_speech_hit = (not in_speech and active_subs >= min_broadband_subs and jump_ratio >= 3.0)
        is_mid_speech_sfx = (
            in_speech
            and float(onset_env[pk]) >= 1.8 * thresh_onset
            and active_subs >= strong_broadband_subs
            and (jump_ratio >= 5.0 or pk_flat >= 0.42)
        )
        if is_non_speech_hit or is_mid_speech_sfx:
            transient_candidates.append((float(onset_env[pk]), t_ev))

    if int(max_events_per_min) > 0:
        cap_tr = max(1, int(math.ceil(max(duration_sec / 60.0, 1.0 / 60.0) * int(max_events_per_min))))
        transient_candidates.sort(key=lambda x: x[0], reverse=True)
        transient_candidates = transient_candidates[:cap_tr]
    transients_sec = sorted(t for _, t in transient_candidates)

    return {
        "duration_sec": duration_sec,
        "onsets_sec": onsets_sec,
        "speech_intervals_sec": speech_intervals,
        "transients_sec": transients_sec,
    }


def format_hud_timestamp(t_sec: float, frame_idx: int) -> str:
    """Format non-negative clock seconds and 0-based native frame index consistently."""
    total_ms = int(round(max(0.0, float(t_sec)) * 1000.0))
    mins, rem_ms = divmod(total_ms, 60000)
    secs, ms = divmod(rem_ms, 1000)
    return f"T={total_ms / 1000.0:07.3f}s | {mins:02d}:{secs:02d}.{ms:03d} | F{int(frame_idx):04d}"


def compute_audio_envelope_1khz(audio_dict: dict[str, Any] | None) -> np.ndarray | None:
    """Precompute a sanitized, DC-free 1000 Hz (1 ms bin) perceptual amplitude envelope in [0, 1]."""
    if not audio_dict or "waveform" not in audio_dict:
        return None
    wf = audio_dict["waveform"]
    sr = int(audio_dict.get("sample_rate", 0))
    if wf is None or sr <= 0 or wf.numel() == 0:
        return None
    wf_cpu = wf.detach().to(device="cpu", dtype=torch.float32)
    if wf_cpu.ndim == 3:
        wf_cpu = wf_cpu[0]
    elif wf_cpu.ndim == 1:
        wf_cpu = wf_cpu.unsqueeze(0)
    wf_cpu = torch.nan_to_num(wf_cpu, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    wf_cpu = wf_cpu - torch.median(wf_cpu, dim=-1, keepdim=True).values
    mono = torch.sqrt(torch.mean(wf_cpu * wf_cpu, dim=0)).numpy()
    total_samples = int(mono.shape[0])
    if total_samples == 0:
        return None
    num_bins = max(1, int(np.ceil(total_samples * 1000.0 / sr)))
    starts = ((np.arange(num_bins, dtype=np.int64) * sr) // 1000).clip(0, total_samples - 1)
    pooled = np.maximum.reduceat(mono, starts) if sr >= 1000 else mono[starts]
    active = pooled[pooled > 1e-4]
    if active.size == 0:
        return np.zeros(num_bins, dtype=np.float32)
    ref = max(float(np.percentile(active, 99.5)), float(pooled.max()) * 0.5, 1e-3)
    env = np.sqrt(np.clip(pooled / ref, 0.0, 1.0)).astype(np.float32)
    env[pooled <= 1e-4] = 0.0
    return env


def render_timestamp_hud(
    images: torch.Tensor,
    frame_times: list[float],
    frame_indices: list[int],
    env_1khz: np.ndarray | None,
    *,
    placement: str = "top_letterbox",
) -> torch.Tensor:
    """Render timestamp + 1.0s sliding audio envelope HUD in user-selected letterbox or overlay placement.

    Invariants protected:
    - `"top_letterbox"` / `"bottom_letterbox"` prepend/append an even-height exterior banner (`0%` scene occlusion,
      zero `images.clone()` full-tensor memory duplication).
    - `"top_overlay"` / `"bottom_overlay"` slice-render only the `hud_h` rows and concatenate untouched scene rows.
    - Interval max-pooling across `[col_ms_lo, col_ms_hi]` keeps `1 ms` spikes visible at any `bar_w < 1000`.
    - Exterior top/bottom playhead carets + translucent additive center hairline keep `0 ms` peaks visible.
    """
    if images.ndim != 4 or images.shape[0] == 0 or images.shape[-1] not in (3, 4):
        return images
    n_frames, height, width, channels = images.shape
    if len(frame_times) < n_frames or len(frame_indices) < n_frames or min(height, width) < 48:
        return images

    mode = normalize_hud_placement(placement)
    is_letterbox = mode in ("top_letterbox", "bottom_letterbox")
    is_top = mode in ("top_letterbox", "top_overlay")
    orig_device, orig_dtype = images.device, images.dtype

    scale_basis = min(float(width), float(height) * (16.0 / 9.0))
    pad_x = max(2, int(round(0.025 * scale_basis)))
    bar_w = max(20, min(width, int(round(scale_basis - 2 * pad_x))))
    x0 = (width - bar_w) // 2
    x1 = x0 + bar_w

    font = cv2.FONT_HERSHEY_SIMPLEX
    ref_text = format_hud_timestamp(max(frame_times[:n_frames]), max(frame_indices[:n_frames]))
    fg_thick = max(1, int(round(scale_basis / 320.0)))
    halo_thick = fg_thick + max(2, int(round(scale_basis / 240.0)))
    (base_tw, _), _ = cv2.getTextSize(ref_text, font, 1.0, fg_thick)
    font_scale = (bar_w * 0.98) / max(1, base_tw)
    (tw, th), _ = cv2.getTextSize(ref_text, font, font_scale, fg_thick)

    caret_h = max(3, int(round(0.008 * scale_basis)))
    pad_top = max(2, int(round(0.008 * scale_basis)))
    gap_y = max(2, int(round(0.008 * scale_basis)))
    wave_h = max(10, int(round(0.048 * scale_basis)))
    pad_bot = max(2, int(round(0.008 * scale_basis)))
    hud_h = pad_top + th + gap_y + caret_h + wave_h + caret_h + pad_bot
    if is_letterbox:
        hud_h += hud_h % 2
    else:
        hud_h = min(height, hud_h)

    text_x = x0 + max(0, (bar_w - tw) // 2)
    text_y = min(hud_h - 1, pad_top + th)
    wy0 = min(max(0, hud_h - 3), text_y + gap_y + caret_h)
    wy1 = min(hud_h - 1 - caret_h, wy0 + wave_h)
    if wy1 <= wy0 + 1:
        wy0 = min(max(0, hud_h - 3), text_y + 2)
        wy1 = min(hud_h - 1, wy0 + max(2, hud_h - wy0 - 1))
    eff_wave_h = max(2, wy1 - wy0)

    tick_w = max(1, int(round(scale_basis / 340.0)))
    hair_w = max(1, min(3, int(round(scale_basis / 480.0))))
    cx = x0 + bar_w // 2

    if is_letterbox:
        strip_u8 = np.full((n_frames, hud_h, width, 3), 16, dtype=np.uint8)
    else:
        src_slice = images[:, :hud_h, :, :3] if is_top else images[:, height - hud_h :, :, :3]
        strip_u8 = (
            src_slice.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)
            .numpy()
        )
        strip_u8 = ((strip_u8.astype(np.uint16) * 36) >> 8).astype(np.uint8)

    # Precompute interval bounds [col_lo, col_hi] in relative ms [-500, +500] so narrow bars max-pool without aliasing
    edges_ms = np.linspace(-500.0, 500.0, bar_w + 1, dtype=np.float32)
    col_lo_rel = np.floor(edges_ms[:-1]).astype(np.int64)
    col_hi_rel = np.maximum(col_lo_rel + 1, np.ceil(edges_ms[1:]).astype(np.int64))
    mid_col = bar_w // 2
    tick_cols = [int(round((m / 10.0) * (bar_w - 1))) for m in range(11)]
    tick_tooth = max(2, int(round(eff_wave_h * 0.28)))

    for idx in range(n_frames):
        canvas = np.ascontiguousarray(strip_u8[idx])
        if wy1 > wy0 + 1:
            cv2.rectangle(canvas, (x0, wy0), (x1 - 1, wy1 - 1), (12, 14, 18), -1)
            if env_1khz is not None and env_1khz.size > 0:
                center_ms = int(round(frame_times[idx] * 1000.0))
                lo_idx = center_ms + col_lo_rel
                hi_idx = center_ms + col_hi_rel
                amps = np.zeros(bar_w, dtype=np.float32)
                in_range = (hi_idx > 0) & (lo_idx < env_1khz.size)
                if np.any(in_range):
                    c_starts = np.maximum(0, lo_idx[in_range])
                    c_ends = np.minimum(env_1khz.size, hi_idx[in_range])
                    # Fast vectorized max-pooling across each pixel column's 1ms bin span
                    valid_cols = np.nonzero(in_range)[0]
                    same_step = np.all((c_ends - c_starts) == 1)
                    if same_step:
                        amps[valid_cols] = env_1khz[c_starts]
                    else:
                        amps[valid_cols] = np.array(
                            [float(env_1khz[s:e].max()) if e > s else 0.0 for s, e in zip(c_starts, c_ends)],
                            dtype=np.float32,
                        )
                heights = np.round(amps * (eff_wave_h - 2)).astype(np.int32)
                wave_roi = canvas[wy0 + 1 : wy1, x0:x1]
                rh = wave_roi.shape[0]
                row_from_bottom = (rh - 1 - np.arange(rh, dtype=np.int32))[:, None]
                mask = row_from_bottom < heights[None, :]
                past_mask = mask.copy()
                past_mask[:, mid_col:] = False
                fut_mask = mask.copy()
                fut_mask[:, :mid_col] = False
                wave_roi[past_mask] = (55, 235, 255)
                wave_roi[fut_mask] = (235, 165, 45)

            for ti, tc in enumerate(tick_cols):
                if ti == 5:
                    continue
                tx = x0 + tc
                x_l = max(x0, tx - tick_w // 2)
                x_r = min(x1 - 1, x_l + tick_w - 1)
                canvas[wy0:wy1, x_l : x_r + 1] = (
                    canvas[wy0:wy1, x_l : x_r + 1].astype(np.uint16) // 2 + 55
                ).astype(np.uint8)
                tooth = tick_tooth + (max(1, tick_tooth // 3) if ti in (0, 10) else 0)
                canvas[wy0 : min(wy1, wy0 + tooth), x_l : x_r + 1] = (235, 235, 235)
                canvas[max(wy0, wy1 - tooth) : wy1, x_l : x_r + 1] = (235, 235, 235)

            cv2.rectangle(canvas, (x0, wy0), (x1 - 1, wy1 - 1), (150, 155, 165), max(1, tick_w // 2))

            # Non-occluding center playhead: translucent additive hairline inside waveform + exterior yellow carets
            hx0 = max(x0, cx - hair_w // 2)
            hx1 = min(x1, hx0 + hair_w)
            inner = canvas[wy0 + 1 : wy1 - 1, hx0:hx1].astype(np.uint16)
            blended = np.clip((inner * 150 + np.array([255, 255, 120], dtype=np.uint16) * 106) >> 8, 0, 255).astype(np.uint8)
            canvas[wy0 + 1 : wy1 - 1, hx0:hx1] = blended

            caret_half_w = max(2, caret_h)
            top_pts = np.array([[cx - caret_half_w, max(0, wy0 - caret_h)], [cx + caret_half_w, max(0, wy0 - caret_h)], [cx, wy0]], dtype=np.int32)
            bot_pts = np.array([[cx - caret_half_w, min(hud_h - 1, wy1 + caret_h)], [cx + caret_half_w, min(hud_h - 1, wy1 + caret_h)], [cx, wy1]], dtype=np.int32)
            cv2.fillConvexPoly(canvas, top_pts, (255, 255, 120))
            cv2.fillConvexPoly(canvas, bot_pts, (255, 255, 120))

        label = format_hud_timestamp(frame_times[idx], frame_indices[idx])
        cv2.putText(canvas, label, (text_x, text_y), font, font_scale, (0, 0, 0), halo_thick, cv2.LINE_AA)
        cv2.putText(canvas, label, (text_x, text_y), font, font_scale, (255, 255, 255), fg_thick, cv2.LINE_AA)
        strip_u8[idx] = canvas

    strip_rgb = (
        torch.from_numpy(strip_u8)
        .to(dtype=torch.float32)
        .div_(255.0)
        .to(device=orig_device, dtype=orig_dtype)
    )
    if channels == 4:
        if is_letterbox:
            alpha_strip = torch.ones((n_frames, hud_h, width, 1), device=orig_device, dtype=orig_dtype)
        else:
            alpha_strip = images[:, :hud_h, :, 3:4] if is_top else images[:, height - hud_h :, :, 3:4]
        strip_tensor = torch.cat((strip_rgb, alpha_strip), dim=-1)
    else:
        strip_tensor = strip_rgb

    if is_letterbox:
        return torch.cat((strip_tensor, images), dim=1) if is_top else torch.cat((images, strip_tensor), dim=1)
    if is_top:
        return torch.cat((strip_tensor, images[:, hud_h:, :, :]), dim=1)
    return torch.cat((images[:, : height - hud_h, :, :], strip_tensor), dim=1)


def parse_offset_seconds(raw_offset: Any) -> float | None:
    """Parse Protobuf Duration strings ('0.120s', '120ms', '01:02.340', '01:02.340s') or floats into seconds."""
    if raw_offset is None:
        return None
    if isinstance(raw_offset, (int, float)):
        return float(raw_offset)
    s = str(raw_offset).strip()
    if not s:
        return None
    low = s.lower()
    if low.endswith("ms"):
        return float(low[:-2].strip()) / 1000.0
    if low.endswith("s"):
        low = low[:-1].strip()
    if ":" in low:
        fields = [float(p) for p in low.split(":")]
        if len(fields) == 2:
            return fields[0] * 60.0 + fields[1]
        if len(fields) == 3:
            return fields[0] * 3600.0 + fields[1] * 60.0 + fields[2]
    return float(low)


def extract_transcription_words_from_response(
    response: Any,
    *,
    time_offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Extract word-level and segment-level offsets from google-genai 2.34.0 `part.audio_transcription`.

    Raises `RuntimeError` if the response was blocked or returned zero candidates so blocked/failed
    ASR responses never masquerade as silent audio or poison caches.
    """
    prompt_fb = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_fb, "block_reason", None) if prompt_fb is not None else None
    if block_reason is not None and str(getattr(block_reason, "name", block_reason)).upper() not in ("", "NONE", "BLOCK_REASON_UNSPECIFIED"):
        raise RuntimeError(f"gemini-transcribe-1 request was blocked ({block_reason}).")

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        raise RuntimeError("gemini-transcribe-1 returned no candidates.")

    finish_reason = getattr(candidates[0], "finish_reason", None)
    finish_name = str(getattr(finish_reason, "name", finish_reason) or "").upper()
    if finish_name in _BLOCKED_FINISH_REASONS:
        raise RuntimeError(f"gemini-transcribe-1 stopped with finish_reason={finish_name}.")

    entries: list[dict[str, Any]] = []
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    for part in parts:
        transcription = getattr(part, "audio_transcription", None)
        if transcription is not None:
            speaker = str(getattr(transcription, "speaker_label", None) or "").strip()
            words = getattr(transcription, "words", None) or []
            if words:
                for w_info in words:
                    word_str = str(getattr(w_info, "word", None) or "").strip()
                    s_sec = parse_offset_seconds(getattr(w_info, "start_offset", None))
                    e_sec = parse_offset_seconds(getattr(w_info, "end_offset", None))
                    if word_str and s_sec is not None:
                        s_adj = round(max(0.0, s_sec + time_offset_sec), 3)
                        e_raw = e_sec if e_sec is not None else s_sec
                        e_adj = round(max(s_adj, e_raw + time_offset_sec), 3)
                        entries.append({
                            "word": word_str,
                            "start": s_adj,
                            "end": e_adj,
                            "speaker": speaker,
                        })
            else:
                seg_text = str(getattr(transcription, "text", None) or "").strip()
                s_sec = parse_offset_seconds(getattr(transcription, "start_offset", None))
                e_sec = parse_offset_seconds(getattr(transcription, "end_offset", None))
                if seg_text and s_sec is not None:
                    s_adj = round(max(0.0, s_sec + time_offset_sec), 3)
                    e_raw = e_sec if e_sec is not None else s_sec
                    e_adj = round(max(s_adj, e_raw + time_offset_sec), 3)
                    entries.append({
                        "word": seg_text,
                        "start": s_adj,
                        "end": e_adj,
                        "speaker": speaker,
                    })
    return entries


def transcribe_audio_word_timestamps(
    client: Any,
    audio_bytes: bytes,
    mime_type: str,
    *,
    timeout_sec: float = 30.0,
    diarization: bool = False,
    is_vertex: bool = False,
) -> list[dict[str, Any]]:
    """Run GenerateContent `gemini-transcribe-1` with VERBATIM `word_timestamp=True` and pinned API version."""
    api_ver = "v1beta1" if is_vertex else "v1beta"
    transcribe_kwargs: dict[str, Any] = {"word_timestamp": True}
    if diarization:
        transcribe_kwargs["diarization"] = True
    cfg = types.GenerateContentConfig(
        audio_transcription_config=types.AudioTranscriptionConfig(**transcribe_kwargs),
        http_options=types.HttpOptions(
            api_version=api_ver,
            timeout=max(1000, int(float(timeout_sec) * 1000)),
        ),
    )
    contents = [
        types.UserContent(
            parts=[types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)]
        )
    ]
    resp = client.models.generate_content(
        model="gemini-transcribe-1",
        contents=contents,
        config=cfg,
    )
    return extract_transcription_words_from_response(resp)


def format_word_timestamps(
    labeled_blocks: list[tuple[str, list[dict[str, Any]]]],
    *,
    show_labels: bool = False,
) -> str:
    """Format `gemini-transcribe-1` word-level offsets while preserving exact stream labels (`VIDEO AUDIO`, `AUDIO k`)."""
    non_empty = [(label, words) for label, words in labeled_blocks if words]
    if not non_empty:
        return ""
    lines = [
        "[ASR WORD TIMESTAMPS SS.mmm] Exact spoken word boundaries; preserve exact decimals without .0/.5s rounding:"
    ]
    for label, words in non_empty:
        prefix = f"[{label}] " if show_labels else ""
        tokens: list[str] = []
        for w in words:
            spk = str(w.get("speaker") or "").strip()
            spk_tag = f"({spk})" if spk else ""
            tokens.append(f"{w['start']:06.3f}-{w['end']:06.3f}{spk_tag}:{w['word']}")
        lines.append(prefix + "W: " + " ".join(tokens))
    return "\n".join(lines)


def build_grounding_reference_text(
    *,
    has_hud: bool = False,
    hud_placement: str = "top_letterbox",
    pad_offset_sec: float = 0.0,
    clock_origin: str = "source_media",
    video_dsp_anchors: dict[str, Any] | None = None,
    audio_dsp_anchors: list[dict[str, Any]] | None = None,
    video_asr_words: list[dict[str, Any]] | None = None,
    audio_asr_words: list[list[dict[str, Any]]] | None = None,
) -> str:
    """Assemble the complete sub-second grounding reference block injected before the user prompt."""
    sections: list[str] = []
    norm_placement = normalize_hud_placement(hud_placement)
    norm_origin = normalize_clock_origin(clock_origin)
    pos_text = "top" if norm_placement.startswith("top_") else "bottom"

    if pad_offset_sec > 0.0:
        if norm_origin == "source_media":
            sections.append(
                f"[START PADDING CALIBRATION] The encoded MP4 container begins with `+{pad_offset_sec:.3f}s` of "
                f"silent black lead-in padding (`t_source = t_container - {pad_offset_sec:.3f}s`). All HUD clocks "
                "and timeline anchors below already report exact `0.000s`-origin source-clip timestamps; always "
                "report source-clip timestamps."
            )
        else:
            sections.append(
                f"[START PADDING CALIBRATION] The encoded MP4 container begins with `+{pad_offset_sec:.3f}s` of "
                "silent black lead-in padding, and all HUD clocks and timeline anchors below use raw padded "
                "container time (`0.000s` = start of padded container)."
            )

    if has_hud:
        sections.append(
            f"[VISUAL TIMECODE & WAVEFORM HUD] Each content video frame displays a {pos_text} banner "
            "`T=SSS.MMMs | MM:SS.mmm | F####` and a 1.000s sliding audio envelope (`-500ms` left to `+500ms` right "
            "with `100ms` tick marks and center playhead carets/hairline at `0ms`). Read exact millisecond "
            "timestamps from `T=` / `MM:SS.mmm` and interpolate audio peaks between `100ms` ticks around the center "
            "playhead. Never round dialogue or sound timestamps to whole (`.0s`) or half (`.5s`) seconds."
        )

    has_video_stream = video_dsp_anchors is not None or video_asr_words is not None
    num_audio_streams = max(len(audio_dsp_anchors or []), len(audio_asr_words or []))
    show_stream_labels = (has_video_stream and num_audio_streams > 0) or num_audio_streams > 1

    dsp_blocks: list[tuple[str, dict[str, Any]]] = []
    if video_dsp_anchors and (video_dsp_anchors.get("speech_intervals_sec") or video_dsp_anchors.get("transients_sec")):
        dsp_blocks.append(("VIDEO AUDIO", video_dsp_anchors))
    if audio_dsp_anchors:
        multi_aud = len(audio_dsp_anchors) > 1
        for idx, anc in enumerate(audio_dsp_anchors, 1):
            if anc.get("speech_intervals_sec") or anc.get("transients_sec"):
                label = f"AUDIO {idx}" if multi_aud else "AUDIO"
                dsp_blocks.append((label, anc))

    if dsp_blocks:
        lines = [
            "[ACOUSTIC TIMELINE ANCHORS SS.mmm] Measured 10ms-precision signal boundaries (`S`=85-3600Hz speech "
            "activity, `T`=broadband sound/SFX transient peak). Anchor dialogue and sound events to these exact "
            "millisecond decimals and never round to `.0` or `.5` seconds:"
        ]
        for label, anc in dsp_blocks:
            prefix = f"[{label}] " if show_stream_labels else ""
            sp = anc.get("speech_intervals_sec", [])
            tr = anc.get("transients_sec", [])
            if sp:
                lines.append(prefix + "S: " + " ".join(f"{s:06.3f}-{e:06.3f}" for s, e in sp))
            if tr:
                lines.append(prefix + "T: " + " ".join(f"{t:06.3f}" for t in tr))
        sections.append("\n".join(lines))

    asr_labeled: list[tuple[str, list[dict[str, Any]]]] = []
    if video_asr_words:
        asr_labeled.append(("VIDEO AUDIO", video_asr_words))
    if audio_asr_words:
        multi_aud_asr = len(audio_asr_words) > 1
        for idx, words in enumerate(audio_asr_words, 1):
            if words:
                label = f"AUDIO {idx}" if multi_aud_asr else "AUDIO"
                asr_labeled.append((label, words))
    if asr_labeled:
        formatted_asr = format_word_timestamps(asr_labeled, show_labels=show_stream_labels)
        if formatted_asr:
            sections.append(formatted_asr)

    return "\n\n".join(s for s in sections if s)
