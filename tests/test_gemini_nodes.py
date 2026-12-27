import os
import hashlib
import json
import threading
from io import BytesIO
from types import SimpleNamespace

import google.auth
import google.genai.models
import pytest
import torch
from PIL import Image

from custom_nodes.ComfyUI_Gemini_Expanded_API import gemini_nodes
from custom_nodes.ComfyUI_Gemini_Expanded_API.response_schema import SSL_GeminiResponseSchema, default_state, default_entry


@pytest.fixture
def structured_client(monkeypatch):
    node = gemini_nodes.SSL_GeminiTextPrompt
    for cache in (node._cache, node._client_cache, node._context_cache, node._seed_map_cache):
        cache.clear()
    captured = SimpleNamespace(calls=[], creations=[], clients=[], responses=[], cache_error=None, on_client=None)

    class Models:
        def generate_content(self, **kwargs):
            captured.calls.append({**kwargs, "config": kwargs["config"].model_copy(deep=True)})
            response = captured.responses.pop(0) if captured.responses else [('final', '{"answer":"ok"}')]
            if callable(response):
                response = response()
            if isinstance(response, Exception):
                raise response
            if hasattr(response, "candidates"):
                return response
            parts = [SimpleNamespace(text=text, thought=kind == "thought", inline_data=None) for kind, text in response]
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))])

    class Caches:
        def create(self, **kwargs):
            captured.creations.append(kwargs)
            if captured.cache_error:
                raise captured.cache_error
            return SimpleNamespace(name=f"cachedContents/{len(captured.creations)}")

    class Client:
        def __init__(self, **kwargs):
            captured.clients.append(kwargs)
            if captured.on_client:
                captured.on_client()
            self.models, self.caches = Models(), Caches()

    monkeypatch.setattr(gemini_nodes.genai, "Client", Client)
    yield captured
    for cache in (node._cache, node._client_cache, node._context_cache, node._seed_map_cache):
        cache.clear()


@pytest.mark.parametrize("model, settings", [
    ("gemini-2.5-flash", {}), ("gemini-3.1-pro-preview", {"thinking_level": "high"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_3_7_FLASH, {"thinking_level": "medium"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_3_8_FLASH, {"thinking_level": "medium"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_ARGON, {"thinking_level": "medium"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_ARGON_CYBER_PERMISSIVE, {"thinking_level": "high"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_CARBON, {"thinking_level": "medium"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_CARBON_CYBER_PERMISSIVE, {"thinking_level": "high"}),
    (gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_HYDROGEN, {"thinking_level": "high"}),
])
@pytest.mark.parametrize("client_config", [{}, {"vertexai_express": True}, {"use_vertexai_env": True, "vertexai_project": "test", "vertexai_location": "global"}])
def test_builder_schema_reaches_generate_content(structured_client, monkeypatch, model, settings, client_config):
    target = gemini_nodes.SSL_GeminiTextPrompt.define_schema().inputs[-2]
    assert target.get_io_type() == SSL_GeminiResponseSchema.define_schema().outputs[0].get_io_type() == "GEMINI_RESPONSE_SCHEMA"
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    state = default_state()
    state["entries"]["n1"] = default_entry("string")
    state["entries"]["n1"]["name"] = "answer"
    state["entries"]["n0"]["fields"] = ["n1"]
    state["next_id"] = 2
    schema = SSL_GeminiResponseSchema.execute(json.dumps(state))[0]
    args = _execute_kwargs(_config(api_key="test", **client_config))
    args.update(model=model, response_schema=schema, include_thoughts=True, **settings)
    structured_client.responses = [[("thought", "thinking"), ("final", '{"answer":'), ("final", ' "ok"}')]]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert output[0] == output[3] == '{"answer": "ok"}'
    assert output[4] == "thinking"
    sent = structured_client.calls[0]["config"]
    assert sent.response_mime_type == "application/json"
    assert sent.response_json_schema == schema
    assert sent.response_schema is None


@pytest.mark.parametrize("schema", [None, {}])
def test_absent_schema_is_distinct_from_empty_schema(structured_client, schema):
    structured_client.responses = [[("thought", "separate"), ("final", "{}")]]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(_config()), response_schema=schema)
    assert output[0] == "{}"
    assert output[3] == ("" if schema is None else "{}")
    assert output[4] == "separate"
    assert structured_client.calls[0]["config"].response_mime_type == (None if schema is None else "application/json")


@pytest.mark.parametrize("text", [' {"x": 1}\n', '[1, 2]', '"hello"', '1', '1.2', 'true', 'null'])
def test_structured_json_keeps_original_text(structured_client, text):
    structured_client.responses = [[("final", text)]]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(_config()), response_schema={})
    assert output[0] == output[3] == text


@pytest.mark.parametrize("text", ["", "{", '```json\n{}\n```', "NaN", "Infinity", "-Infinity", '{"x":NaN}'])
def test_invalid_structured_answer_is_not_cached(structured_client, text):
    structured_client.responses = [[("thought", "must not leak"), ("final", text)]]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(_config()), response_schema={}, use_seed=True, seed=4)
    assert output[0].startswith("API call/processing error:")
    assert output[3] == output[4] == ""
    assert not gemini_nodes.SSL_GeminiTextPrompt._cache


def test_truncated_structured_answer_reports_max_tokens_and_supports_retry(structured_client, capsys):
    truncated = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="MAX_TOKENS"),
                content=SimpleNamespace(parts=[SimpleNamespace(text='{"timeline": [{"visual": "cut mid-str', thought=False, inline_data=None)]),
            )
        ],
        usage_metadata=SimpleNamespace(candidates_token_count=5800, thoughts_token_count=2392, total_token_count=9200),
    )
    structured_client.responses = [truncated]
    args = _execute_kwargs(_config())
    args.update(response_schema={}, max_output_tokens=8192, use_seed=True, seed=4)
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert "Finish Reason: MAX_TOKENS" in output[0]
    assert "output_tokens=5800" in output[0]
    assert "thoughts_tokens=2392" in output[0]
    assert "max_output_tokens=8192" in output[0]
    assert "increase max_output_tokens" in output[0]
    assert output[3] == output[4] == ""
    assert "cut mid-str" in capsys.readouterr().out
    assert not gemini_nodes.SSL_GeminiTextPrompt._cache

    structured_client.responses = [truncated, [("final", '{"ok": true}')]]
    args.update(retry_pattern="Finish Reason: MAX_TOKENS", max_retries=1)
    recovered = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert recovered[0] == recovered[3] == '{"ok": true}'
    assert len(structured_client.calls) == 3


def test_schema_snapshot_and_result_cache(structured_client):
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    structured_client.on_client = lambda: schema["properties"].update(extra={"type": "number"})
    structured_client.responses = [[("thought", "saved thought"), ("final", '{"answer":"ok"}')]]
    args = _execute_kwargs(_config())
    args.update(use_seed=True, seed=7, response_schema=schema)
    first = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    sent = structured_client.calls[0]["config"].response_json_schema
    assert "extra" not in sent["properties"]
    args["response_schema"] = sent
    second = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert len(structured_client.calls) == 1
    assert second[3] == first[3] and second[4] == "saved thought"
    assert len(next(iter(gemini_nodes.SSL_GeminiTextPrompt._cache.values()))) == 5
    args["response_schema"] = schema
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert len(structured_client.calls) == 2
    args["response_schema"] = None
    assert gemini_nodes.SSL_GeminiTextPrompt.execute(**args)[3] == ""
    assert len(structured_client.calls) == 3


@pytest.mark.parametrize("failure", [False, True])
def test_schema_changes_reuse_context_and_survive_cache_fallback(structured_client, failure):
    if failure:
        structured_client.cache_error = RuntimeError("cache unavailable")
    args = _execute_kwargs(_config(use_cache=True))
    for schema in ({"type": "object"}, {"type": "object", "description": "changed"}):
        gemini_nodes.SSL_GeminiTextPrompt.execute(**args, response_schema=schema)
        assert structured_client.calls[-1]["config"].response_json_schema == schema
        assert structured_client.calls[-1]["config"].response_mime_type == "application/json"
    assert len(structured_client.creations) == (2 if failure else 1)
    if not failure:
        assert structured_client.calls[0]["config"].cached_content == structured_client.calls[1]["config"].cached_content


def test_expired_context_recreation_keeps_schema(structured_client):
    structured_client.responses = [RuntimeError("cached content expired"), [("final", "{}")]]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(_config(use_cache=True)), response_schema={})
    assert output[3] == "{}"
    assert len(structured_client.creations) == 2
    assert all(call["config"].response_json_schema == {} for call in structured_client.calls)


def test_regex_retry_uses_only_final_text_and_keeps_latest_thoughts(structured_client):
    structured_client.responses = [
        [("thought", "old"), ("final", '{"answer":"retry"}')],
        [("thought", "retry in thought only"), ("final", '{"answer":"done"}')],
    ]
    args = _execute_kwargs(_config())
    args.update(response_schema={}, use_seed=True, seed=5, retry_pattern="retry", max_retries=2)
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert len(structured_client.calls) == 2
    assert output[3] == '{"answer":"done"}'
    assert output[4] == "retry in thought only"
    assert all(call["config"].response_json_schema == {} for call in structured_client.calls)
    key = next(iter(gemini_nodes.SSL_GeminiTextPrompt._seed_map_cache))
    assert key[1][-1] == "{}"
    assert len(key[1]) == len(next(iter(gemini_nodes.SSL_GeminiTextPrompt._cache)))


def test_failed_retry_and_outer_exception_are_not_cached(structured_client, monkeypatch):
    node = gemini_nodes.SSL_GeminiTextPrompt
    structured_client.responses = [[("thought", "old"), ("final", '"retry"')], RuntimeError("failed")]
    args = _execute_kwargs(_config())
    args.update(response_schema={}, use_seed=True, seed=5, retry_pattern="retry", max_retries=1)
    output = node.execute(**args)
    assert output[3] == output[4] == ""
    assert not node._cache and not node._seed_map_cache
    def broken(**_kwargs):
        raise RuntimeError("config failed")
    monkeypatch.setattr(node, "_build_generate_content_config", broken)
    output = node.execute(**args)
    assert output[0].startswith("Unhandled error:")
    assert output[3] == output[4] == ""
    assert not node._cache


@pytest.mark.parametrize("schema", [[], {"bad": float("nan")}, {"bad": object()}])
def test_bad_schema_fails_before_client_creation(structured_client, schema):
    with pytest.raises((ValueError, TypeError)):
        gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(_config()), response_schema=schema)
    assert not structured_client.clients


def test_schema_rejects_effective_image_generation_only(structured_client):
    args = _execute_kwargs(_config())
    args.update(include_images=True, response_schema={}, model="gemini-3-pro-image")
    with pytest.raises(ValueError, match="image generation"):
        gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert not structured_client.clients
    args.update(model="gemini-2.5-flash", image_inputs={"image_1": torch.zeros(1, 8, 8, 3)})
    assert gemini_nodes.SSL_GeminiTextPrompt.execute(**args)[3] == '{"answer":"ok"}'


def test_schema_order_and_request_settings_isolate_retry_seed_keys(structured_client):
    node = gemini_nodes.SSL_GeminiTextPrompt
    args = _execute_kwargs(_config())
    args.update(model="gemini-3.1-pro-preview", use_seed=True, seed=7, retry_pattern="never", max_retries=1,
                response_schema={"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}, thinking_level="low")
    node.execute(**args)
    for change in [
        {"response_schema": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}},
        {"thinking_level": "high"}, {"media_resolution": "high"}, {"max_retries": 2}, {"retry_pattern": "different"},
    ]:
        node.execute(**{**args, **change})
    assert len(node._seed_map_cache) == len(node._cache) == len(structured_client.calls) == 6


def test_success_then_retry_timeout_discards_outputs(structured_client):
    release = threading.Event()
    completed = threading.Event()
    def block():
        try:
            release.wait(timeout=1)
            raise RuntimeError("released")
        finally:
            completed.set()
    structured_client.responses = [[("thought", "first"), ("final", '"retry"')], block]
    args = _execute_kwargs(_config())
    args.update(response_schema={}, use_seed=True, seed=4, retry_pattern="retry", max_retries=1, timeout=0.01,
                timeout_fallback_text="fallback")
    try:
        output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    finally:
        release.set()
        completed.wait(timeout=1)
    assert output[0] == "fallback"
    assert output[3] == output[4] == ""
    assert not gemini_nodes.SSL_GeminiTextPrompt._cache
    assert not gemini_nodes.SSL_GeminiTextPrompt._seed_map_cache




def test_cache_seed_explicitly_enables_seed_widget_control():
    inputs = gemini_nodes.SSL_GeminiAPIKeyConfig.INPUT_TYPES()
    kind, options = inputs["optional"]["cache_seed"]
    assert kind == "INT"
    assert options["control_after_generate"] is True
    assert options["min"] == 0
    assert options["max"] == 2147483647


@pytest.mark.parametrize("use_cache", [False, True])
def test_torch_seed_generation_preserves_request_and_fingerprint(structured_client, monkeypatch, use_cache):
    node = gemini_nodes.SSL_GeminiTextPrompt
    def forbidden(*args, **kwargs):
        raise AssertionError("Seed handling must not use global random generators")
    monkeypatch.setattr(gemini_nodes.random, "randint", forbidden)
    monkeypatch.setattr(gemini_nodes.random, "seed", forbidden)
    monkeypatch.setattr(gemini_nodes.np.random, "seed", forbidden)
    monkeypatch.setattr(torch, "manual_seed", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    before = torch.get_rng_state().clone()
    generated = node._handle_seed(True, 0)
    assert 0 <= generated < 2147483647
    assert node._handle_seed(False, 7) is None
    args = _execute_kwargs(_config(use_cache=use_cache, cache_seed=123))
    args.update(use_seed=True, seed=456)
    first = node.execute(**args)
    second = node.execute(**args)
    assert first[2] == second[2] == (123 if use_cache else 456)
    assert len(structured_client.calls) == 1
    assert structured_client.calls[0]["config"].seed == first[2]
    node._cache.clear()
    structured_client.calls.clear()
    structured_client.responses = [[("final", "retry")], [("final", "done")]]
    result = node.execute(**args, retry_pattern="retry", max_retries=1)
    assert len(structured_client.calls) == 2
    assert 0 <= result[2] < 2147483647
    assert structured_client.calls[-1]["config"].seed == result[2]
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("value", [130610794845696, 450167232274663, 303772010844099, 854079365259032])
@pytest.mark.parametrize("use_cache", [False, True])
def test_high_precision_seed_is_retained_in_fingerprint_but_mapped_for_api(structured_client, use_cache, value):
    node = gemini_nodes.SSL_GeminiTextPrompt
    args = _execute_kwargs(_config(use_cache=use_cache, cache_seed=value))
    args.update(use_seed=True, seed=value)
    first = node.execute(**args)
    wire_seed = structured_client.calls[-1]["config"].seed
    assert 0 <= wire_seed < 2**31
    assert first[2] == wire_seed
    fingerprint = next(iter(node._cache))
    assert fingerprint[14] == value
    if use_cache:
        assert fingerprint[17] == value
    node.execute(**args)
    assert len(structured_client.calls) == 1
    node._cache.clear()
    assert node.execute(**args)[2] == wire_seed
    assert structured_client.calls[-1]["config"].seed == wire_seed


def test_unseeded_image_branch_also_respects_wire_seed_range(structured_client):
    args = _execute_kwargs(_config())
    args.update(model="gemini-3-pro-image", include_images=True, use_seed=False, seed=854079365259032)
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert 0 <= structured_client.calls[-1]["config"].seed < 2**31


def _execute_kwargs(config):
    return {
        "config": config,
        "prompt": "test prompt",
        "system_instruction": "test system instruction",
        "model": "gemini-2.0-flash",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 128,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "thinking_budget": 0,
    }


def _config(**overrides):
    config = {
        "api_key": "",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
    }
    config.update(overrides)
    return config


def _install_success_client(monkeypatch, captured):
    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()


class FakeVideo:
    def __init__(self, data):
        self.data = data
        self.save_calls = []

    def save_to(self, buffer, format, codec):
        self.save_calls.append((format, codec))
        buffer.write(self.data)


def _video_config(data, fps=1):
    return {"video": FakeVideo(data), "fps": fps}


def test_image_autogrow_is_last_input():
    schema = gemini_nodes.SSL_GeminiTextPrompt.define_schema()

    assert schema.inputs[-4].id == "video"
    assert schema.inputs[-3].id == "audio"
    assert schema.inputs[-3].optional is True
    assert schema.inputs[-2].id == "response_schema"
    assert schema.inputs[-2].optional is True
    assert schema.inputs[-1].id == "image_inputs"
    assert "audio" in gemini_nodes.SSL_GeminiTextPrompt.INPUT_TYPES()["optional"]
    assert "response_schema" in gemini_nodes.SSL_GeminiTextPrompt.INPUT_TYPES()["optional"]
    assert [output.id for output in schema.outputs] == ["text", "image", "final_actual_seed", "structured_output", "thoughts"]


def test_video_config_exposes_native_video_and_integer_fps():
    schema = gemini_nodes.SSL_GeminiVideoConfig.define_schema()
    fps = next(input_ for input_ in schema.inputs if input_.id == "fps")
    pad_at_start = next(input_ for input_ in schema.inputs if input_.id == "pad_at_start")
    duration_aware_padding = next(input_ for input_ in schema.inputs if input_.id == "duration_aware_padding")
    ts_grounding = next(input_ for input_ in schema.inputs if input_.id == "timestamp_grounding")

    assert [input_.id for input_ in schema.inputs] == [
        "video",
        "fps",
        "pad_at_start",
        "duration_aware_padding",
        "timestamp_grounding",
    ]
    assert isinstance(ts_grounding, gemini_nodes.IO.DynamicCombo.Input)
    assert ts_grounding.optional is True
    dsp_ids = ["speech_snr_db", "speech_merge_gap_ms", "transient_prominence", "transient_min_gap_ms", "max_events_per_min"]
    hud_ids = ["hud_placement", "hud_downsample_to_fps"]
    assert {opt.key: [child.id for child in opt.inputs] for opt in ts_grounding.options} == {
        "none": [],
        "dsp_timeline": ["clock_origin", *dsp_ids],
        "visual_hud": [*hud_ids, "clock_origin"],
        "hybrid_hud_and_dsp": [*hud_ids, "clock_origin", *dsp_ids],
        "hybrid_hud_dsp_and_asr": [*hud_ids, "clock_origin", *dsp_ids, "asr_diarization"],
    }
    assert [opt.key for opt in ts_grounding.options] == list(gemini_nodes.timestamp_grounding.VIDEO_GROUNDING_MODES)
    all_ts_inputs = ts_grounding.get_all()
    child_ts_inputs = all_ts_inputs[1:]
    assert len(child_ts_inputs) == len({id(inp) for inp in child_ts_inputs})
    assert all(getattr(inp, "tooltip", None) for inp in all_ts_inputs)
    assert all(not getattr(inp, "advanced", False) for inp in child_ts_inputs)
    assert fps.default == 1
    assert fps.min == 1
    assert fps.max == 24
    assert pad_at_start.default is False
    assert duration_aware_padding.default is False
    native_video = object()
    output = gemini_nodes.SSL_GeminiVideoConfig.execute(native_video, 2, True, True)
    assert output[0] == {
        "video": native_video,
        "fps": 2,
        "pad_at_start": True,
        "duration_aware_padding": True,
        "timestamp_grounding": "none",
        "hud_placement": "top_letterbox",
        "hud_downsample_to_fps": True,
        "clock_origin": "source_media",
        "speech_snr_db": 10.0,
        "speech_merge_gap_ms": 120,
        "transient_prominence": 4.0,
        "transient_min_gap_ms": 40,
        "max_events_per_min": 0,
        "asr_diarization": False,
    }
    dyn_out = gemini_nodes.SSL_GeminiVideoConfig.execute(
        native_video,
        4,
        False,
        False,
        timestamp_grounding={
            "timestamp_grounding": "visual_hud",
            "hud_placement": "bottom_letterbox",
            "timestamp_grounding.hud_downsample_to_fps": False,
            "clock_origin": "padded_container",
        },
    )
    assert dyn_out[0]["timestamp_grounding"] == "visual_hud"
    assert dyn_out[0]["hud_placement"] == "bottom_letterbox"
    assert dyn_out[0]["hud_downsample_to_fps"] is False
    assert dyn_out[0]["clock_origin"] == "padded_container"
    assert dyn_out[0]["speech_snr_db"] == 10.0
    assert dyn_out[0]["asr_diarization"] is False


def test_video_start_padding_matches_resolution_and_half_sampling_interval(monkeypatch):
    images = torch.ones((4, 3, 5, 3))
    waveform = torch.ones((1, 2, 8000))
    video = SimpleNamespace(
        get_components=lambda: gemini_nodes.Types.VideoComponents(
            images=images,
            audio={"waveform": waveform, "sample_rate": 8000},
            frame_rate=4,
        ),
        get_bit_depth=lambda: 8,
        get_color_space=lambda: "sRGB",
    )
    captured = {}

    class CapturingVideo:
        def __init__(self, components, bit_depth, color_space):
            captured.update(components=components, bit_depth=bit_depth, color_space=color_space)

        def save_to(self, buffer, format, codec):
            buffer.write(b"padded-video")

    monkeypatch.setattr(gemini_nodes, "VideoFromComponents", CapturingVideo)

    video_bytes, mime_type = gemini_nodes.SSL_GeminiTextPrompt._serialize_video(video, fps=2, pad_at_start=True)

    assert video_bytes == b"padded-video"
    assert mime_type == "video/mp4"
    assert captured["components"].frame_rate == 4
    assert captured["components"].images.shape == (5, 3, 5, 3)
    assert torch.count_nonzero(captured["components"].images[0]) == 0
    assert torch.equal(captured["components"].images[1], images[0])
    assert captured["components"].audio["waveform"].shape[-1] == 10000
    assert torch.count_nonzero(captured["components"].audio["waveform"][..., :2000]) == 0


def test_duration_aware_padding_preserves_native_fps_and_rounds_down_to_frames(monkeypatch):
    images = torch.ones((422, 1, 1, 3))
    video = SimpleNamespace(
        get_components=lambda: gemini_nodes.Types.VideoComponents(images=images, frame_rate=40),
        get_duration=lambda: 10.559,
        get_bit_depth=lambda: 8,
        get_color_space=lambda: "sRGB",
    )
    captured = {}

    class CapturingVideo:
        def __init__(self, components, bit_depth, color_space):
            captured["components"] = components

        def save_to(self, buffer, format, codec):
            buffer.write(b"duration-aware-video")

    monkeypatch.setattr(gemini_nodes, "VideoFromComponents", CapturingVideo)

    gemini_nodes.SSL_GeminiTextPrompt._serialize_video(
        video,
        fps=4,
        pad_at_start=True,
        duration_aware_padding=True,
    )

    components = captured["components"]
    assert components.frame_rate == 40
    assert components.images.shape[0] == 22 + images.shape[0]
    assert torch.count_nonzero(components.images[:22]) == 0
    assert torch.equal(components.images[22], images[0])


def test_context_cache_reuses_full_input_after_local_fingerprint_miss(monkeypatch):
    captured = {"creates": [], "generations": []}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            captured["creates"].append(kwargs)
            return SimpleNamespace(name="cachedContents/test", expire_time=None)

        @staticmethod
        def update(**kwargs):
            raise AssertionError("TTL should not update")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["generations"].append(kwargs)
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            self.caches = FakeCaches()
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()
    config = {
        "api_key": "test-key",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
        "use_cache": True,
        "cache_ttl_minutes": 15,
        "cache_seed": 123,
    }
    kwargs = _execute_kwargs(config)
    kwargs.update(
        use_seed=True,
        seed=1,
        video=_video_config(b"normalized-video", fps=2),
        image_inputs={"image_1": torch.full((1, 2, 2, 3), 0.25)},
    )

    first = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    kwargs["seed"] = 2
    second = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    third = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert first[0] == second[0] == third[0] == "ok"
    assert len(captured["creates"]) == 1
    create_config = captured["creates"][0]["config"]
    assert create_config.system_instruction == "test system instruction"
    assert create_config.ttl == "900s"
    assert create_config.contents[0].parts[0].inline_data.mime_type == "image/png"
    assert create_config.contents[0].parts[1].inline_data.data == b"normalized-video"
    assert create_config.contents[0].parts[1].inline_data.mime_type == "video/mp4"
    assert create_config.contents[0].parts[1].video_metadata.fps == 2
    assert create_config.contents[0].parts[-1].text == "test prompt"
    assert len(create_config.contents[0].parts) == 3
    assert len(captured["generations"]) == 2
    assert all(call["contents"] == " " for call in captured["generations"])
    assert all(call["config"].cached_content == "cachedContents/test" for call in captured["generations"])
    assert all(call["config"].system_instruction is None for call in captured["generations"])
    assert all(call["config"].seed == 123 for call in captured["generations"])


def test_context_cache_creation_failure_uses_original_request(monkeypatch):
    captured = {}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            raise RuntimeError("unsupported cache")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured.update(kwargs)
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            self.caches = FakeCaches()
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()
    config = {
        "api_key": "test-key",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
        "use_cache": True,
        "cache_ttl_minutes": 60,
        "cache_seed": 456,
    }
    kwargs = _execute_kwargs(config)
    kwargs.update(
        model="gemini-3-pro-image",
        include_images=True,
        use_seed=True,
        seed=1,
    )

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert captured["contents"] == "test prompt"
    assert captured["config"].cached_content is None
    assert captured["config"].system_instruction[0].text == "test system instruction"
    assert captured["config"].seed == 456

    kwargs.update(use_seed=False, seed=2)
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert captured["config"].seed is None

    kwargs["config"] = config | {"use_cache": False}
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert captured["config"].seed == 2


def test_missing_context_cache_is_recreated_once(monkeypatch):
    captured = {"creates": 0, "generations": 0}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            captured["creates"] += 1
            return SimpleNamespace(
                name=f"cachedContents/test-{captured['creates']}",
                expire_time=None,
            )

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["generations"] += 1
            if captured["generations"] == 1:
                raise RuntimeError("cached content not found")
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            self.caches = FakeCaches()
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()
    config = {
        "api_key": "test-key",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
        "use_cache": True,
        "cache_ttl_minutes": 60,
        "cache_seed": 456,
    }
    kwargs = _execute_kwargs(config)
    kwargs.update(use_seed=True, seed=1)

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert captured == {"creates": 2, "generations": 2}


def test_context_cache_ttl_change_updates_existing_resource():
    captured = {"creates": 0, "updates": []}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            captured["creates"] += 1
            return SimpleNamespace(name="cachedContents/test", expire_time=None)

        @staticmethod
        def update(**kwargs):
            captured["updates"].append(kwargs)
            return SimpleNamespace(name="cachedContents/test", expire_time=None)

    client = SimpleNamespace(caches=FakeCaches())
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()

    first = gemini_nodes.SSL_GeminiTextPrompt._get_or_create_context_cache(
        client, ("context",), "gemini-2.0-flash", "prompt", "system", 15
    )
    second = gemini_nodes.SSL_GeminiTextPrompt._get_or_create_context_cache(
        client, ("context",), "gemini-2.0-flash", "prompt", "system", 30
    )

    assert first == second == "cachedContents/test"
    assert captured["creates"] == 1
    assert len(captured["updates"]) == 1
    assert captured["updates"][0]["config"].ttl == "1800s"


def test_context_cache_identity_covers_every_cached_input():
    build_key = gemini_nodes.SSL_GeminiTextPrompt._build_context_cache_key
    base = build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-a", "video/mp4", 1, ["image-a"], "low")
    variants = {
        build_key(("standard", "key-b"), "model-a", "system-a", "prompt-a", "video-a", "video/mp4", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-b", "system-a", "prompt-a", "video-a", "video/mp4", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-b", "prompt-a", "video-a", "video/mp4", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-b", "video-a", "video/mp4", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-b", "video/mp4", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-a", "video/webm", 1, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-a", "video/mp4", 2, ["image-a"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-a", "video/mp4", 1, ["image-b"], "low"),
        build_key(("standard", "key-a"), "model-a", "system-a", "prompt-a", "video-a", "video/mp4", 1, ["image-a"], "high"),
    }

    assert base not in variants
    assert len(variants) == 9


def test_video_is_normalized_sent_first_and_locally_fingerprinted(monkeypatch):
    captured = {"generations": []}

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["generations"].append(kwargs)
            part = SimpleNamespace(text="ok", inline_data=None)
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    kwargs = _execute_kwargs(_config(api_key="test-key"))
    kwargs.update(
        model="gemini-3-flash-preview",
        media_resolution="low",
        use_seed=True,
        seed=7,
        video=_video_config(b"video-a", fps=2),
    )

    first = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    kwargs["video"] = _video_config(b"video-a", fps=2)
    second = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    kwargs["video"] = _video_config(b"video-b", fps=2)
    third = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert first[0] == second[0] == third[0] == "ok"
    assert len(captured["generations"]) == 2
    parts = captured["generations"][0]["contents"][0].parts
    assert parts[0].inline_data.data == b"video-a"
    assert parts[0].inline_data.mime_type == "video/mp4"
    assert parts[0].media_resolution.level == "MEDIA_RESOLUTION_LOW"
    assert parts[-1].text == "test prompt"
    assert kwargs["video"]["video"].save_calls == [
        (gemini_nodes.Types.VideoContainer.MP4, gemini_nodes.Types.VideoCodec.H264)
    ]


def test_video_at_inline_limit_returns_clear_error(monkeypatch):
    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "VIDEO_INLINE_LIMIT_BYTES", 4)
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config()),
        video=_video_config(b"1234"),
    )

    assert output[0] == "Error processing input video: Gemini video input must be smaller than 100 MB after MP4/H.264 normalization."


def test_vertex_video_over_cache_blob_limit_uses_full_request(monkeypatch):
    captured = {"cache_creates": 0, "generations": []}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            captured["cache_creates"] += 1
            raise AssertionError("Vertex cache creation must be skipped")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["generations"].append(kwargs)
            part = SimpleNamespace(text="ok", inline_data=None)
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeClient:
        def __init__(self, **kwargs):
            self.caches = FakeCaches()
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "VERTEX_CACHE_INLINE_LIMIT_BYTES", 1)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()
    config = _config(api_key="test-key", vertexai_express=True, use_cache=True, cache_seed=11)

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(config),
        use_seed=True,
        seed=2,
        video=_video_config(b"12"),
    )

    assert output[0] == "ok"
    assert captured["cache_creates"] == 0
    assert len(captured["generations"]) == 1
    assert captured["generations"][0]["contents"] != " "
    assert captured["generations"][0]["config"].seed == 11


def test_vertex_config_socket_ids_remain_stable():
    schema = gemini_nodes.SSL_GeminiAPIKeyConfig.define_schema()

    assert [input_.id for input_ in schema.inputs] == [
        "api_key",
        "api_version",
        "use_vertexai_env",
        "vertexai_express",
        "vertexai_project",
        "vertexai_location",
        "google_application_credentials",
        "use_cache",
        "cache_ttl_minutes",
        "cache_seed",
        "safety_override",
    ]
    assert all(input_.optional for input_ in schema.inputs[-4:])


def test_image_inputs_use_clean_autogrow_socket_ids():
    schema = gemini_nodes.SSL_GeminiTextPrompt.define_schema()
    image_inputs = next(input_ for input_ in schema.inputs if input_.id == "image_inputs")

    assert image_inputs.template.min == 0
    assert image_inputs.template.names[:3] == [
        "image_1",
        "image_2",
        "image_3",
    ]
    assert image_inputs.template.names[-1] == "image_100"
    assert not {"input_image", "input_image_2"} & {input_.id for input_ in schema.inputs}


def test_image_inputs_flatten_in_numeric_socket_and_batch_order():
    first_batch = torch.stack(
        [
            torch.full((2, 2, 3), 0.1),
            torch.full((2, 2, 3), 0.2),
            torch.full((2, 2, 3), 0.3),
            torch.full((2, 2, 3), 0.4),
            torch.full((2, 2, 3), 0.5),
        ]
    )
    second_socket = torch.full((1, 2, 2, 3), 0.6)

    frames, batch_counts = gemini_nodes.SSL_GeminiTextPrompt._ordered_image_frames(
        {
            "image_2": second_socket,
            "image_1": first_batch,
        }
    )

    assert [(socket, index) for socket, index, _ in frames] == [
        ("image_1", 0),
        ("image_1", 1),
        ("image_1", 2),
        ("image_1", 3),
        ("image_1", 4),
        ("image_2", 0),
    ]
    assert [round(float(frame[0, 0, 0]), 1) for _, _, frame in frames] == [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
    ]
    assert batch_counts == [("image_1", 5), ("image_2", 1)]


def test_image_inputs_reject_non_bhwc_tensor_with_socket_name():
    with pytest.raises(ValueError, match=r"Gemini image_2 must be a BHWC image tensor"):
        gemini_nodes.SSL_GeminiTextPrompt._ordered_image_frames(
            {"image_2": torch.zeros((2, 2, 3))}
        )


def test_all_ordered_images_are_sent_to_gemini_2_and_3_before_prompt(monkeypatch):
    captured = {"call_count": 0}

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["call_count"] += 1
            captured.update(kwargs)
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    config = {
        "api_key": "test-key",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
    }
    kwargs = _execute_kwargs(config)
    kwargs["image_inputs"] = {
        "image_2": torch.full((1, 2, 2, 3), 0.6),
        "image_1": torch.stack(
            [
                torch.full((2, 2, 3), 0.1),
                torch.full((2, 2, 3), 0.2),
                torch.full((2, 2, 3), 0.3),
                torch.full((2, 2, 3), 0.4),
                torch.full((2, 2, 3), 0.5),
            ]
        ),
    }

    def assert_ordered_parts():
        assert captured["call_count"] == 1
        assert len(captured["contents"]) == 1
        parts = captured["contents"][0].parts
        assert len(parts) == 7
        assert parts[-1].text == "test prompt"
        pixels = [
            Image.open(BytesIO(part.inline_data.data)).getpixel((0, 0))[0]
            for part in parts[:-1]
        ]
        assert pixels == [25, 51, 76, 102, 127, 153]

    for model in ("gemini-2.0-flash", "gemini-3-flash-preview"):
        captured.clear()
        captured["call_count"] = 0
        kwargs["model"] = model
        output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

        assert output[0] == "ok"
        assert_ordered_parts()

    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    kwargs["config"] = config | {"use_vertexai_env": True, "api_key": ""}
    kwargs["model"] = "gemini-2.5-flash"
    captured.clear()
    captured["call_count"] = 0

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert_ordered_parts()


def test_fingerprint_hashes_every_ordered_image():
    common = {
        "config": {"api_key": "key", "api_version": "v1"},
        "prompt": "prompt",
        "system_instruction": "system",
        "model": "gemini-2.0-flash",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 128,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "thinking_budget": 0,
        "use_seed": True,
        "seed": 1,
    }
    first = torch.zeros((1, 2, 2, 3))
    second = torch.ones((1, 2, 2, 3))

    fingerprint_a, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        image_inputs={"image_1": first, "image_2": second},
    )
    fingerprint_b, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        image_inputs={"image_1": second, "image_2": first},
    )

    assert fingerprint_a != fingerprint_b


def test_api_key_is_hashed_in_fingerprint():
    api_key = "secret-api-key"
    fingerprint, cached = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        config={"api_key": api_key, "api_version": "v1"},
        prompt="prompt",
        system_instruction="system",
        model="gemini-2.0-flash",
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=128,
        include_images=False,
        aspect_ratio="None",
        bypass_mode="None",
        thinking_budget=0,
        use_seed=True,
        seed=1,
    )

    assert cached is None
    assert api_key not in fingerprint[0]
    assert hashlib.sha256(api_key.encode("utf-8")).hexdigest() in fingerprint[0]


def test_false_vertex_environment_value_is_rejected(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setattr(
        gemini_nodes.genai,
        "Client",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("Client must not be created")),
    )
    config = {
        "api_key": "",
        "api_version": "v1",
        "use_vertexai_env": True,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
    }

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(config))

    assert output[0] == (
        "Invalid Enterprise/Vertex AI configuration: GOOGLE_GENAI_USE_ENTERPRISE or "
        "GOOGLE_GENAI_USE_VERTEXAI must be enabled when use_vertexai_env is true"
    )


def test_adc_path_is_loaded_and_passed_to_vertex_client(monkeypatch, tmp_path):
    credentials_path = tmp_path / "application_default_credentials.json"
    credentials_path.write_text("{}", encoding="utf-8")
    credentials = object()
    captured = {}

    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setattr(
        google.auth,
        "load_credentials_from_file",
        lambda path, scopes: (credentials, "credentials-project"),
    )

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            part = SimpleNamespace(text="ok", inline_data=None)
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    config = {
        "api_key": "",
        "api_version": "v1",
        "use_vertexai_env": True,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": str(credentials_path),
    }

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(config))

    assert output[0] == "ok"
    assert captured["enterprise"] is True
    assert "vertexai" not in captured
    assert captured["credentials"] is credentials
    assert captured["project"] == "credentials-project"


def test_enterprise_environment_takes_precedence_over_legacy_vertex(monkeypatch):
    captured = {}
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    _install_success_client(monkeypatch, captured)

    with pytest.warns(UserWarning, match="GOOGLE_GENAI_USE_ENTERPRISE takes precedence"):
        output = gemini_nodes.SSL_GeminiTextPrompt.execute(
            **_execute_kwargs(_config(use_vertexai_env=True))
        )

    assert output[0] == "ok"
    assert captured["enterprise"] is True
    assert captured["project"] == "test-project"
    assert captured["location"] == "global"


def test_vertex_environment_mode_defaults_to_enterprise_when_selector_is_absent(monkeypatch):
    captured = {}
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    _install_success_client(monkeypatch, captured)

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config(use_vertexai_env=True))
    )

    assert output[0] == "ok"
    assert captured["enterprise"] is True


def test_malformed_enterprise_environment_value_is_rejected(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "yes")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setattr(
        gemini_nodes.genai,
        "Client",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("Client must not be created")),
    )

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config(use_vertexai_env=True))
    )

    assert output[0] == (
        "Invalid Enterprise/Vertex AI configuration: "
        "GOOGLE_GENAI_USE_ENTERPRISE must be true, false, 1, or 0"
    )


def test_enterprise_express_requires_only_api_key(monkeypatch):
    captured = {}
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    _install_success_client(monkeypatch, captured)

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config(api_key="express-key", vertexai_express=True))
    )

    assert output[0] == "ok"
    assert captured["enterprise"] is True
    assert captured["api_key"] == "express-key"
    assert "project" not in captured
    assert "location" not in captured


def test_proxy_uses_sdk_http_options_without_mutating_environment(monkeypatch):
    captured = {}
    monkeypatch.setenv("HTTP_PROXY", "http://existing-proxy:9000")
    _install_success_client(monkeypatch, captured)

    kwargs = _execute_kwargs(_config(api_key="test-key"))
    kwargs.update(use_proxy=True, proxy_host="proxy.example", proxy_port=8080)
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert output[0] == "ok"
    assert captured["http_options"].client_args == {
        "proxy": "http://proxy.example:8080"
    }
    assert os.environ["HTTP_PROXY"] == "http://existing-proxy:9000"


def test_confirmed_current_models_are_visible_without_deprecated_image_aliases():
    schema = gemini_nodes.SSL_GeminiTextPrompt.define_schema()
    model_input = next(input_ for input_ in schema.inputs if input_.id == "model")
    input_ids = [input_.id for input_ in schema.inputs]
    aspect_ratio = next(input_ for input_ in schema.inputs if input_.id == "aspect_ratio")
    image_size = next(input_ for input_ in schema.inputs if input_.id == "image_size")

    assert model_input.default == "gemini-helium"
    for model in (
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-carbon-cyber-permissive",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-nano-banana-3",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-3-pro-image",
    ):
        assert model in model_input.options

    for deprecated in (
        "gemini-2.0-flash",
        "gemini-2.5-flash",
        "gemini-4-argon",
        "gemini-4-argon-cyber-permissive",
        "gemini-2.5-flash-image-preview",
        "nano-banana-pro-preview",
    ):
        assert deprecated not in model_input.options
    assert input_ids[input_ids.index("include_images") + 1] == "aspect_ratio"
    assert aspect_ratio.options == ["None", "1:1", "9:16", "16:9", "3:4", "4:3", "3:2", "2:3", "5:4", "4:5", "21:9"]
    assert aspect_ratio.default == "None"
    assert input_ids[input_ids.index("timeout_fallback_text") + 1] == "image_size"
    assert image_size.options == ["None", "512", "1K", "2K", "4K", "8K"]
    assert image_size.default == "None"


def test_image_config_omits_none_aspect_ratio():
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-3.1-flash-image",
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=8192,
        seed=7,
        include_images=True,
        response_modalities=["TEXT", "IMAGE"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=0,
        include_thoughts=False,
        media_resolution="unspecified",
    )

    assert config.response_modalities == ["TEXT", "IMAGE"]
    assert config.image_config is None


def test_image_config_preserves_concrete_aspect_ratio():
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-3-pro-image",
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=8192,
        seed=7,
        include_images=True,
        response_modalities=["IMAGE", "TEXT"],
        aspect_ratio="16:9",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=0,
        include_thoughts=False,
        media_resolution="unspecified",
    )

    assert config.image_config.aspect_ratio == "16:9"


@pytest.mark.parametrize(
    ("model", "image_size"),
    [
        ("gemini-3.1-flash-image", "2K"),
        ("gemini-nano-banana-3", "8K"),
    ],
)
def test_image_config_preserves_requested_image_size(model, image_size):
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model=model,
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=8192,
        seed=7,
        include_images=True,
        response_modalities=["IMAGE", "TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=0,
        include_thoughts=False,
        media_resolution="unspecified",
        image_size=image_size,
    )

    assert config.image_config.aspect_ratio is None
    assert config.image_config.image_size == image_size


@pytest.mark.parametrize(
    ("model", "image_size", "allowed"),
    [
        ("gemini-3.1-flash-lite-image", "2K", "1K"),
        ("gemini-3-pro-image", "512", "1K, 2K, 4K"),
        ("gemini-3-pro-image", "8K", "1K, 2K, 4K"),
        ("gemini-3.1-flash-image", "8K", "512, 1K, 2K, 4K"),
        ("gemini-nano-banana-3", "512", "1K, 2K, 4K, 8K"),
    ],
)
def test_image_config_rejects_unsupported_image_size(model, image_size, allowed):
    with pytest.raises(ValueError, match=rf"^{model} image_size must be one of: {allowed}\.$"):
        gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
            model=model,
            temperature=1.0,
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
            seed=7,
            include_images=True,
            response_modalities=["IMAGE", "TEXT"],
            aspect_ratio="None",
            padded_system_instruction="system",
            thinking_level="None",
            thinking_budget=0,
            include_thoughts=False,
            media_resolution="unspecified",
            image_size=image_size,
        )


def test_enterprise_image_config_allows_all_people():
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-3.1-flash-image",
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        max_output_tokens=8192,
        seed=7,
        include_images=True,
        response_modalities=["IMAGE", "TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=0,
        include_thoughts=False,
        media_resolution="unspecified",
        allow_all_people=True,
    )

    assert config.image_config.aspect_ratio is None
    assert config.image_config.person_generation == "ALLOW_ALL"


@pytest.mark.parametrize(
    ("selected_level", "expected_level"),
    [("None", "medium"), ("low", "low"), ("medium", "medium"), ("high", "high")],
)
def test_gemini_3_7_uses_supported_thinking_levels(selected_level, expected_level):
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-3.7-flash",
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        max_output_tokens=1024,
        seed=7,
        include_images=False,
        response_modalities=["TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level=selected_level,
        thinking_budget=4096,
        include_thoughts=True,
        media_resolution="unspecified",
    )

    assert config.thinking_config.thinking_level.value == expected_level.upper()
    assert config.thinking_config.thinking_budget is None
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None


def test_gemini_3_8_uses_gemini_3_thinking_config():
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-3.8-flash",
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        max_output_tokens=1024,
        seed=7,
        include_images=False,
        response_modalities=["TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=4096,
        include_thoughts=True,
        media_resolution="unspecified",
    )

    assert config.thinking_config.thinking_level.value == "MEDIUM"
    assert config.thinking_config.thinking_budget is None
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None


def test_gemini_3_8_rejects_minimal_thinking_level():
    with pytest.raises(ValueError, match="gemini-3.8-flash thinking_level"):
        gemini_nodes.SSL_GeminiTextPrompt._resolve_gemini_3_7_thinking_level(
            "minimal", gemini_nodes.SSL_GeminiTextPrompt.GEMINI_3_8_FLASH
        )


def test_gemini_4_argon_uses_gemini_3_thinking_config():
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-4-argon",
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        max_output_tokens=1024,
        seed=7,
        include_images=False,
        response_modalities=["TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=4096,
        include_thoughts=True,
        media_resolution="unspecified",
    )

    assert config.thinking_config.thinking_level.value == "MEDIUM"
    assert config.thinking_config.thinking_budget is None
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None

    # Cyber permissive variant defaults to HIGH thinking level
    config_cyber = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model="gemini-4-argon-cyber-permissive",
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        max_output_tokens=1024,
        seed=7,
        include_images=False,
        response_modalities=["TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level="None",
        thinking_budget=4096,
        include_thoughts=True,
        media_resolution="unspecified",
    )
    assert config_cyber.thinking_config.thinking_level.value == "HIGH"
    assert config_cyber.thinking_config.thinking_budget is None
    assert config_cyber.temperature is None
    assert config_cyber.top_p is None
    assert config_cyber.top_k is None


def test_gemini_4_argon_rejects_minimal_thinking_level():
    with pytest.raises(ValueError, match="gemini-4-argon thinking_level"):
        gemini_nodes.SSL_GeminiTextPrompt._resolve_gemini_3_7_thinking_level(
            "minimal", gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_ARGON
        )
    with pytest.raises(ValueError, match="gemini-4-argon-cyber-permissive thinking_level"):
        gemini_nodes.SSL_GeminiTextPrompt._resolve_gemini_3_7_thinking_level(
            "minimal", gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_ARGON_CYBER_PERMISSIVE
        )


def test_gemini_4_argon_fingerprint_omits_sampling_params():
    common = {
        "config": {"api_key": "key", "api_version": "v1"},
        "prompt": "prompt",
        "system_instruction": "system",
        "model": "gemini-4-argon",
        "max_output_tokens": 1024,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "use_seed": False,
        "seed": 0,
        "include_thoughts": True,
    }

    fp1, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.1,
        top_p=0.5,
        top_k=10,
        thinking_budget=0,
        thinking_level="medium",
    )
    fp2, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.9,
        top_p=0.99,
        top_k=90,
        thinking_budget=1000,
        thinking_level="medium",
    )
    assert fp1 == fp2


def test_gemini_4_argon_skips_explicit_context_cache(structured_client):
    structured_client.responses = [[("final", "argon response")]]
    args = _execute_kwargs(_config(use_cache=True, cache_seed=42))
    args["model"] = "gemini-4-argon"
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert output[0] == "argon response"
    assert len(structured_client.calls) == 1
    # Explicit cache was not set on the request config
    assert structured_client.calls[0]["config"].cached_content is None


def test_gemini_3_7_fingerprint_matches_effective_request_controls():
    common = {
        "config": {"api_key": "key", "api_version": "v1"},
        "prompt": "prompt",
        "system_instruction": "system",
        "model": "gemini-3.7-flash",
        "max_output_tokens": 1024,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "use_seed": False,
        "seed": 0,
        "include_thoughts": True,
    }

    default_fingerprint, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        thinking_budget=0,
        thinking_level="None",
    )
    explicit_medium_fingerprint, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        thinking_budget=8192,
        thinking_level="medium",
    )
    high_fingerprint, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        thinking_budget=8192,
        thinking_level="high",
    )
    minimal_fingerprint, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=1.0,
        top_p=0.95,
        top_k=40,
        thinking_budget=8192,
        thinking_level="minimal",
    )
    low_fingerprint, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.2,
        top_p=0.7,
        top_k=10,
        thinking_budget=0,
        thinking_level="low",
    )

    assert default_fingerprint == explicit_medium_fingerprint
    assert high_fingerprint != default_fingerprint
    assert minimal_fingerprint == low_fingerprint


def test_gemini_3_7_coerces_minimal_to_low_with_warning(capsys):
    resolved = gemini_nodes.SSL_GeminiTextPrompt._resolve_gemini_3_7_thinking_level(
        "minimal"
    )

    assert resolved == "low"
    assert "does not support minimal thinking; using low instead" in capsys.readouterr().out


def test_gemini_4_placeholder_matches_3_6_without_ui_exposure():
    placeholder = gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_FLASH_PREVIEW
    reference = "gemini-3.6-flash"

    for capability_list in (
        gemini_nodes.SSL_GeminiTextPrompt.THINKING_MODELS,
        gemini_nodes.SSL_GeminiTextPrompt.GEN3_THINKING_MODELS,
        gemini_nodes.SSL_GeminiTextPrompt.IMAGE_MODELS,
        gemini_nodes.SSL_GeminiTextPrompt.MEDIA_RES_MODELS,
    ):
        assert (placeholder in capability_list) == (reference in capability_list)

    schema = gemini_nodes.SSL_GeminiTextPrompt.define_schema()
    model_input = next(input_ for input_ in schema.inputs if input_.id == "model")
    assert placeholder not in model_input.options


def test_timeout_returns_custom_fallback_without_caching(monkeypatch):
    release_request = threading.Event()

    class BlockingModels:
        @staticmethod
        def generate_content(**kwargs):
            release_request.wait(timeout=1)
            raise RuntimeError("request released")

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = BlockingModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    config = {
        "api_key": "test-key",
        "api_version": "v1",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
    }
    kwargs = _execute_kwargs(config)
    kwargs.update(
        use_seed=True,
        seed=123,
        timeout=0.01,
        timeout_fallback_text="configured fallback",
    )

    try:
        output = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    finally:
        release_request.set()

    assert output[0] == "configured fallback"
    assert output[3] == output[4] == ""
    assert gemini_nodes.SSL_GeminiTextPrompt._cache == {}


def test_gemini_safety_config_node():
    schema = gemini_nodes.SSL_GeminiSafetyConfig.define_schema()
    assert schema.node_id == "SSL_GeminiSafetyConfig"
    assert schema.category == "API/Gemini"

    output = gemini_nodes.SSL_GeminiSafetyConfig.execute()
    custom_safety = output[0]
    assert isinstance(custom_safety, list)
    assert len(custom_safety) == 9  # default jailbreak is 'default' so omitted
    assert all(s["threshold"] == "off" for s in custom_safety)
    assert all(s["method"] == "severity" for s in custom_safety)


def test_gemini_safety_override_reached_generate_content(structured_client):
    safety_out = gemini_nodes.SSL_GeminiSafetyConfig.execute(
        harassment="block_low_and_above",
        hate_speech="block_medium_and_above",
        method="probability",
    )
    custom_safety = safety_out[0]

    config = _config(
        api_key="test-key",
        safety_override=custom_safety,
    )
    args = _execute_kwargs(config)
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert structured_client.clients[0]["enterprise"] is False
    call = structured_client.calls[0]
    sent_safety = call["config"].safety_settings
    assert sent_safety is not None
    assert len(sent_safety) == 5
    assert all("IMAGE" not in str(s.category) for s in sent_safety)

    harass = next(s for s in sent_safety if "HARASSMENT" in str(s.category))
    assert "BLOCK_LOW_AND_ABOVE" in str(harass.threshold)

    hate = next(s for s in sent_safety if "HATE_SPEECH" in str(s.category))
    assert "BLOCK_MEDIUM_AND_ABOVE" in str(hate.threshold)
    assert all(s.method is None for s in sent_safety)
    google.genai.models._GenerateContentConfig_to_mldev(SimpleNamespace(vertexai=False), call["config"])
    xhigh_payload = google.genai.models._GenerateContentConfig_to_mldev(
        SimpleNamespace(vertexai=False),
        google.genai.types.GenerateContentConfig(
            thinking_config=google.genai.types.ThinkingConfig(thinking_level="xhigh")
        ),
    )
    thinking_cfg = xhigh_payload["thinkingConfig"]
    thinking_lvl = thinking_cfg["thinkingLevel"] if isinstance(thinking_cfg, dict) else thinking_cfg.thinking_level
    assert str(getattr(thinking_lvl, "value", thinking_lvl)).upper() == "XHIGH"
    size_8k_payload = google.genai.models._GenerateContentConfig_to_mldev(
        SimpleNamespace(vertexai=False),
        google.genai.types.GenerateContentConfig(image_config=google.genai.types.ImageConfig(image_size="8K")),
    )
    image_cfg = size_8k_payload["imageConfig"]
    image_sz = image_cfg["imageSize"] if isinstance(image_cfg, dict) else image_cfg.image_size
    assert image_sz == "8K"

    ent_config = _config(
        api_key="test-key",
        vertexai_express=True,
        safety_override=custom_safety,
    )
    gemini_nodes.SSL_GeminiTextPrompt.execute(**_execute_kwargs(ent_config))

    assert structured_client.clients[-1]["enterprise"] is True
    ent_call = structured_client.calls[-1]
    ent_safety = ent_call["config"].safety_settings
    assert ent_safety is not None
    assert len(ent_safety) == 9

    ent_harass = next(s for s in ent_safety if "HARASSMENT" in str(s.category) and "IMAGE" not in str(s.category))
    assert "BLOCK_LOW_AND_ABOVE" in str(ent_harass.threshold)
    assert "PROBABILITY" in str(ent_harass.method)

    ent_hate = next(s for s in ent_safety if "HATE_SPEECH" in str(s.category))
    assert "BLOCK_MEDIUM_AND_ABOVE" in str(ent_hate.threshold)
    assert "PROBABILITY" in str(ent_hate.method)


def test_gemini_enterprise_auto_safety_resolution(structured_client):
    config = _config(api_key="test-key", vertexai_express=True)
    args = _execute_kwargs(config)
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    call = structured_client.calls[0]
    sent_safety = call["config"].safety_settings
    assert sent_safety is not None
    assert len(sent_safety) == 9
    assert all("OFF" in str(s.threshold) for s in sent_safety)
    assert all("SEVERITY" in str(s.method) for s in sent_safety)


def test_gemini_standard_auto_safety_resolution(structured_client):
    config = _config(api_key="test-key")
    args = _execute_kwargs(config)
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    call = structured_client.calls[0]
    sent_safety = call["config"].safety_settings
    assert sent_safety is not None
    assert len(sent_safety) == 5
    assert all("IMAGE" not in str(s.category) for s in sent_safety)
    assert all("BLOCK_NONE" in str(s.threshold) for s in sent_safety)
    assert all(s.method is None for s in sent_safety)


def test_gemini_batch_prompts(structured_client, capsys):
    structured_client.responses = [
        [("final", "Response 1")],
        [("final", "Response 2")],
        [("final", "Response 3")],
    ]
    args = _execute_kwargs(_config())
    args["prompt"] = ["Prompt one", "Prompt two", "Prompt three"]
    args["image_inputs"] = {"image_1": torch.full((1, 2, 2, 3), 0.5)}
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert isinstance(output[0], list)
    assert output[0] == ["Response 1", "Response 2", "Response 3"]
    assert isinstance(output[1], list) and len(output[1]) == 3
    assert isinstance(output[2], list) and len(output[2]) == 3
    assert len(structured_client.calls) == 3
    assert len(structured_client.clients) == 1
    captured_out = capsys.readouterr().out
    assert captured_out.count("Prepared Gemini image inputs: image_1=1, total=1") == 1


def test_gemini_interrupt_aborts_in_flight_call(monkeypatch):
    import time
    import comfy.model_management

    started = threading.Event()

    class SlowModels:
        def generate_content(self, **kwargs):
            started.set()
            time.sleep(5.0)
            return SimpleNamespace(candidates=[])

    class SlowClient:
        def __init__(self, **kwargs):
            self.models = SlowModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", SlowClient)
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    comfy.model_management.interrupt_current_processing(False)

    def trigger_interrupt():
        started.wait(timeout=2.0)
        time.sleep(0.05)
        comfy.model_management.interrupt_current_processing(True)

    interrupter = threading.Thread(target=trigger_interrupt, daemon=True)
    interrupter.start()

    args = _execute_kwargs(_config())
    args["timeout"] = 120
    t0 = time.monotonic()
    with pytest.raises(comfy.model_management.InterruptProcessingException):
        gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    comfy.model_management.interrupt_current_processing(False)


def test_gemini_batch_seeds(structured_client):
    structured_client.responses = [
        [("final", "Resp 1")],
        [("final", "Resp 2")],
    ]
    args = _execute_kwargs(_config())
    args.update(prompt=["Prompt 1", "Prompt 2"], use_seed=True, seed=[[101, 999]])
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert isinstance(output[0], list) and len(output[0]) == 2
    assert output[0] == ["Resp 1", "Resp 2"]
    assert output[2] == [101, 102]
    assert len(structured_client.calls) == 2
    assert structured_client.calls[0]["config"].seed == 101
    assert structured_client.calls[1]["config"].seed == 102
    assert all(fp[14] == 101 for fp in gemini_nodes.SSL_GeminiTextPrompt._cache)

    repeat = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert repeat[0] == ["Resp 1", "Resp 2"]
    assert len(structured_client.calls) == 2


def test_gemini_batch_single_list_element(structured_client):
    structured_client.responses = [
        [("final", "Only response")],
    ]
    args = _execute_kwargs(_config())
    args["prompt"] = ["Only one prompt"]
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert isinstance(output[0], list)
    assert output[0] == ["Only response"]
    assert len(structured_client.calls) == 1


def test_gemini_batch_images_list(structured_client):
    structured_client.responses = [
        [("final", "Img Resp 1")],
        [("final", "Img Resp 2")],
    ]
    args = _execute_kwargs(_config())
    args.update(
        prompt="Describe image",
        image_inputs={
            "image_1": [torch.full((1, 4, 4, 3), 0.1), torch.full((1, 4, 4, 3), 0.2)],
            "image_2": [torch.full((1, 4, 4, 3), 0.3), torch.full((1, 4, 4, 3), 0.4)],
        },
    )
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert isinstance(output[0], list) and len(output[0]) == 2
    assert output[0] == ["Img Resp 1", "Img Resp 2"]
    assert len(structured_client.calls) == 2


def test_gemini_4_carbon_and_hydrogen_schema_and_limits():
    schema = gemini_nodes.SSL_GeminiTextPrompt.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}

    for model_id in (
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-carbon-cyber-permissive",
        "gemini-4-hydrogen",
    ):
        assert model_id in inputs["model"].options
        assert model_id in gemini_nodes.SSL_GeminiTextPrompt.THINKING_MODELS
        assert model_id in gemini_nodes.SSL_GeminiTextPrompt.GEN3_THINKING_MODELS
        assert model_id in gemini_nodes.SSL_GeminiTextPrompt.MEDIA_RES_MODELS
        assert model_id in gemini_nodes.SSL_GeminiTextPrompt.GEMINI_4_MODELS

    assert "gemini-nano-banana-3" in gemini_nodes.SSL_GeminiTextPrompt.IMAGE_MODELS
    assert gemini_nodes.SSL_GeminiTextPrompt.IMAGE_SIZE_BY_SELECTABLE_MODEL["gemini-nano-banana-3"] == (
        "1K",
        "2K",
        "4K",
        "8K",
    )
    assert "minimal" in inputs["thinking_level"].options
    assert "xhigh" in inputs["thinking_level"].options
    assert "8K" in inputs["image_size"].options
    assert inputs["max_output_tokens"].max == 1048576
    assert inputs["timeout"].max == 1200


@pytest.mark.parametrize(
    ("model_id", "selected", "expected"),
    [
        ("gemini-helium", "None", "HIGH"),
        ("gemini-helium", "minimal", "MINIMAL"),
        ("gemini-helium", "xhigh", "XHIGH"),
        ("gemini-4-neon", "None", "HIGH"),
        ("gemini-4-neon", "xhigh", "XHIGH"),
        ("gemini-4-carbon", "None", "MEDIUM"),
        ("gemini-4-carbon-cyber-permissive", "None", "HIGH"),
        ("gemini-4-hydrogen", "None", "HIGH"),
        ("gemini-4-hydrogen", "xhigh", "XHIGH"),
        ("gemini-4-hydrogen", "low", "LOW"),
    ],
)
def test_gemini_4_carbon_and_hydrogen_thinking_config(model_id, selected, expected):
    config = gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
        model=model_id,
        temperature=0.4,
        top_p=0.8,
        top_k=20,
        max_output_tokens=131072,
        seed=7,
        include_images=False,
        response_modalities=["TEXT"],
        aspect_ratio="None",
        padded_system_instruction="system",
        thinking_level=selected,
        thinking_budget=4096,
        include_thoughts=True,
        media_resolution="unspecified",
    )

    assert config.thinking_config.thinking_level.value.upper() == expected
    assert config.thinking_config.thinking_budget is None
    assert config.max_output_tokens == 131072
    assert config.temperature is None
    assert config.top_p is None
    assert config.top_k is None


@pytest.mark.parametrize(
    ("model_id", "bad_level"),
    [
        ("gemini-4-neon", "minimal"),
        ("gemini-4-carbon", "minimal"),
        ("gemini-4-carbon-cyber-permissive", "minimal"),
        ("gemini-4-hydrogen", "minimal"),
        ("gemini-4-carbon", "xhigh"),
        ("gemini-4-carbon-cyber-permissive", "xhigh"),
        ("gemini-4-argon", "xhigh"),
        ("gemini-3.8-flash", "xhigh"),
        ("gemini-3.1-pro-preview", "xhigh"),
    ],
)
def test_gemini_4_invalid_thinking_levels_rejected(model_id, bad_level):
    with pytest.raises(ValueError):
        gemini_nodes.SSL_GeminiTextPrompt._build_generate_content_config(
            model=model_id,
            temperature=1.0,
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
            seed=7,
            include_images=False,
            response_modalities=["TEXT"],
            aspect_ratio="None",
            padded_system_instruction="system",
            thinking_level=bad_level,
            thinking_budget=0,
            include_thoughts=False,
            media_resolution="unspecified",
        )


@pytest.mark.parametrize("model_id", ["gemini-4-carbon", "gemini-4-carbon-cyber-permissive", "gemini-4-hydrogen"])
def test_gemini_4_carbon_and_hydrogen_skip_explicit_context_cache(structured_client, model_id):
    structured_client.responses = [[("final", "gemini4 response")]]
    args = _execute_kwargs(_config(use_cache=True, cache_seed=42))
    args["model"] = model_id
    args["max_output_tokens"] = 131072
    args["timeout"] = 1200

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert output[0] == "gemini4 response"
    assert len(structured_client.calls) == 1
    sent_config = structured_client.calls[0]["config"]
    assert sent_config.cached_content is None
    assert sent_config.max_output_tokens == 131072
    assert sent_config.http_options.timeout == 1200000


@pytest.mark.parametrize("model_id", ["gemini-4-carbon", "gemini-4-hydrogen"])
def test_gemini_4_carbon_and_hydrogen_fingerprint_omits_sampling_params(model_id):
    common = {
        "config": {"api_key": "key", "api_version": "v1"},
        "prompt": "prompt",
        "system_instruction": "system",
        "model": model_id,
        "max_output_tokens": 131072,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "use_seed": False,
        "seed": 0,
    }

    fp1, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.1,
        top_p=0.5,
        top_k=10,
        thinking_budget=0,
        thinking_level="None",
    )
    fp2, _ = gemini_nodes.SSL_GeminiTextPrompt._compute_fingerprint_and_check_cache(
        **common,
        temperature=0.9,
        top_p=0.99,
        top_k=90,
        thinking_budget=1000,
        thinking_level="high" if model_id == "gemini-4-hydrogen" else "medium",
    )
    assert fp1 == fp2


def _make_audio(duration_sec=0.1, sample_rate=16000, channels=2, batch=1, freq=440.0):
    n = int(round(duration_sec * sample_rate))
    t = torch.linspace(0.0, duration_sec, n, dtype=torch.float32)
    base = torch.sin(2.0 * torch.pi * freq * t)
    per_channel = torch.stack([base * (0.5 / (c + 1)) for c in range(channels)], dim=0)
    waveform = torch.stack([per_channel + 0.05 * b for b in range(batch)], dim=0)
    return {"waveform": waveform, "sample_rate": sample_rate}


def test_audio_config_exposes_format_timestamp_and_autogrow():
    schema = gemini_nodes.SSL_GeminiAudioConfig.define_schema()
    assert [input_.id for input_ in schema.inputs] == [
        "format",
        "audio_timestamp",
        "timestamp_grounding",
        "audio_inputs",
    ]
    fmt_input = schema.inputs[0]
    ts_input = schema.inputs[1]
    grounding_input = schema.inputs[2]
    autogrow = schema.inputs[-1]
    dsp_ids = ["speech_snr_db", "speech_merge_gap_ms", "transient_prominence", "transient_min_gap_ms", "max_events_per_min"]
    assert isinstance(grounding_input, gemini_nodes.IO.DynamicCombo.Input)
    assert grounding_input.optional is True
    assert [opt.key for opt in grounding_input.options] == list(gemini_nodes.timestamp_grounding.AUDIO_GROUNDING_MODES)
    assert {opt.key: [child.id for child in opt.inputs] for opt in grounding_input.options} == {
        "none": [],
        "dsp_timeline": dsp_ids,
        "asr_word_timestamps": ["asr_diarization"],
        "dsp_and_asr": [*dsp_ids, "asr_diarization"],
    }
    all_grounding_inputs = grounding_input.get_all()
    child_grounding_inputs = all_grounding_inputs[1:]
    assert len(child_grounding_inputs) == len({id(inp) for inp in child_grounding_inputs})
    assert all(getattr(inp, "tooltip", None) for inp in all_grounding_inputs)
    assert all(not getattr(inp, "advanced", False) for inp in child_grounding_inputs)
    assert fmt_input.options == ["mp3", "flac", "wav"]
    assert fmt_input.default == "mp3"
    assert ts_input.default is False
    assert autogrow.optional is True
    assert autogrow.template.min == 1
    assert autogrow.template.names[:3] == ["audio_1", "audio_2", "audio_3"]
    assert autogrow.template.names[-1] == "audio_100"

    clip = _make_audio()
    output = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="flac",
        audio_timestamp=True,
        audio_inputs={"audio_1": clip},
    )
    assert output[0] == {
        "format": "flac",
        "audio_timestamp": True,
        "timestamp_grounding": "none",
        "speech_snr_db": 10.0,
        "speech_merge_gap_ms": 120,
        "transient_prominence": 4.0,
        "transient_min_gap_ms": 40,
        "max_events_per_min": 0,
        "asr_diarization": False,
        "audio_inputs": {"audio_1": clip},
    }
    dyn_audio = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="wav",
        audio_timestamp=False,
        timestamp_grounding={
            "timestamp_grounding": "dsp_and_asr",
            "speech_snr_db": 14.5,
            "asr_diarization": True,
        },
        **{
            "timestamp_grounding.transient_min_gap_ms": 60,
            "audio_inputs.audio_1": clip,
        },
    )
    assert dyn_audio[0] == {
        "format": "wav",
        "audio_timestamp": False,
        "timestamp_grounding": "dsp_and_asr",
        "speech_snr_db": 14.5,
        "speech_merge_gap_ms": 120,
        "transient_prominence": 4.0,
        "transient_min_gap_ms": 60,
        "max_events_per_min": 0,
        "asr_diarization": True,
        "audio_inputs": {"audio_1": clip},
    }


def test_audio_inputs_flatten_in_numeric_socket_and_batch_order():
    clips, counts = gemini_nodes.SSL_GeminiTextPrompt._ordered_audio_clips(
        {
            "audio_10": _make_audio(batch=1, freq=880.0),
            "audio_2": _make_audio(batch=2, freq=660.0),
            "audio_1": _make_audio(batch=1, freq=440.0),
        }
    )

    assert [(sock, idx) for sock, idx, _, _ in clips] == [
        ("audio_1", 0),
        ("audio_2", 0),
        ("audio_2", 1),
        ("audio_10", 0),
    ]
    assert counts == [("audio_1", 1), ("audio_2", 2), ("audio_10", 1)]


@pytest.mark.parametrize(
    ("audio_format", "expected_mime", "sample_rate"),
    [
        ("mp3", "audio/mp3", 16000),
        ("mp3", "audio/mp3", 20000),
        ("flac", "audio/flac", 24000),
        ("wav", "audio/wav", 16000),
    ],
)
def test_serialize_audio_encodes_supported_formats(audio_format, expected_mime, sample_rate):
    cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format=audio_format,
        audio_timestamp=True,
        audio_inputs={"audio_1": _make_audio(sample_rate=sample_rate, batch=2)},
    )[0]

    items, audio_ts = gemini_nodes.SSL_GeminiTextPrompt._serialize_audio(cfg)

    assert audio_ts is True
    assert len(items) == 2
    for audio_bytes, mime_type in items:
        assert mime_type == expected_mime
        assert len(audio_bytes) > 0


def test_audio_at_inline_limit_returns_clear_error(monkeypatch):
    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "AUDIO_INLINE_LIMIT_BYTES", 4)
    cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_timestamp=False,
        audio_inputs={"audio_1": _make_audio()},
    )[0]

    output = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config()),
        audio=cfg,
    )

    assert output[0] == "Error processing input audio: Gemini audio input must be smaller than 100 MB after normalization."


def test_audio_is_sent_after_video_with_timestamp_and_fingerprinted(structured_client):
    structured_client.responses = [[("final", "ok-1")], [("final", "ok-2")]]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()

    audio_a = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_timestamp=True,
        audio_inputs={"audio_1": _make_audio(freq=440.0), "audio_2": _make_audio(freq=550.0)},
    )[0]
    audio_b = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_timestamp=True,
        audio_inputs={"audio_1": _make_audio(freq=660.0), "audio_2": _make_audio(freq=550.0)},
    )[0]

    kwargs = _execute_kwargs(_config())
    kwargs.update(
        model="gemini-3-flash-preview",
        use_seed=True,
        seed=7,
        video=_video_config(b"vid-bytes", fps=2),
        audio=audio_a,
    )

    first = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    second = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)
    kwargs["audio"] = audio_b
    third = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert first[0] == "ok-1"
    assert second[0] == "ok-1"
    assert third[0] == "ok-2"
    assert len(structured_client.calls) == 2

    sent = structured_client.calls[0]
    parts = sent["contents"][0].parts
    assert [p.inline_data.mime_type for p in parts[:-1]] == ["video/mp4", "audio/mp3", "audio/mp3"]
    assert parts[-1].text == "test prompt"
    assert sent["config"].audio_timestamp is None
    google.genai.models._GenerateContentConfig_to_mldev(SimpleNamespace(vertexai=False), sent["config"])

    ent_kwargs = _execute_kwargs(_config(api_key="test-key", vertexai_express=True))
    ent_kwargs.update(
        model="gemini-3-flash-preview",
        use_seed=True,
        seed=7,
        video=_video_config(b"vid-bytes", fps=2),
        audio=audio_a,
    )
    structured_client.responses.append([("final", "ok-ent")])
    ent_out = gemini_nodes.SSL_GeminiTextPrompt.execute(**ent_kwargs)
    assert ent_out[0] == "ok-ent"
    assert structured_client.calls[-1]["config"].audio_timestamp is True


def test_audio_context_cache_key_and_vertex_blob_skip(monkeypatch):
    build_key = gemini_nodes.SSL_GeminiTextPrompt._build_context_cache_key
    k1 = build_key(("std", "k"), "m", "sys", "p", None, None, None, [], "unspecified", audio_hashes=("h1",), audio_mime_types=("audio/mp3",))
    k2 = build_key(("std", "k"), "m", "sys", "p", None, None, None, [], "unspecified", audio_hashes=("h2",), audio_mime_types=("audio/mp3",))
    k3 = build_key(("std", "k"), "m", "sys", "p", None, None, None, [], "unspecified", audio_hashes=("h1",), audio_mime_types=("audio/wav",))
    assert k1 != k2 and k1 != k3

    captured = {"cache_creates": 0, "generations": 0}

    class FakeCaches:
        @staticmethod
        def create(**kwargs):
            captured["cache_creates"] += 1
            raise AssertionError("Vertex cache creation must be skipped")

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            captured["generations"] += 1
            part = SimpleNamespace(text="ok", inline_data=None)
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeClient:
        def __init__(self, **kwargs):
            self.caches = FakeCaches()
            self.models = FakeModels()

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "VERTEX_CACHE_INLINE_LIMIT_BYTES", 1)
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._context_cache.clear()

    cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_timestamp=False,
        audio_inputs={"audio_1": _make_audio()},
    )[0]
    out = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **_execute_kwargs(_config(api_key="test-key", vertexai_express=True, use_cache=True, cache_seed=11)),
        use_seed=True,
        seed=2,
        audio=cfg,
    )

    assert out[0] == "ok"
    assert captured["cache_creates"] == 0
    assert captured["generations"] == 1


def test_audio_batch_precomputes_single_audio_config(monkeypatch, structured_client):
    structured_client.responses = [[("final", "p1")], [("final", "p2")]]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    serialize_calls = []
    orig_serialize = gemini_nodes.SSL_GeminiTextPrompt._serialize_audio

    def counting_serialize(audio_cfg):
        serialize_calls.append(audio_cfg)
        return orig_serialize(audio_cfg)

    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "_serialize_audio", counting_serialize)
    cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="wav",
        audio_timestamp=False,
        audio_inputs={"audio_1": _make_audio()},
    )[0]
    kwargs = _execute_kwargs(_config())
    kwargs["prompt"] = ["first", "second"]
    kwargs["audio"] = cfg

    out = gemini_nodes.SSL_GeminiTextPrompt.execute(**kwargs)

    assert out[0] == ["p1", "p2"]
    assert len(serialize_calls) == 1


def test_audio_list_input_batches_turns_one_clip_per_turn(structured_client):
    structured_client.responses = [
        [("final", "Turn 1")],
        [("final", "Turn 2")],
        [("final", "Turn 3")],
        [("final", "Turn 4")],
    ]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()

    clips = [
        _make_audio(freq=220.0),
        _make_audio(freq=330.0),
        _make_audio(freq=440.0),
        _make_audio(freq=550.0),
    ]
    audio_cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_inputs={"audio_1": clips},
    )[0]

    args = _execute_kwargs(_config())
    args["audio"] = audio_cfg
    output = gemini_nodes.SSL_GeminiTextPrompt.execute(**args)

    assert isinstance(output[0], list) and len(output[0]) == 4
    assert output[0] == ["Turn 1", "Turn 2", "Turn 3", "Turn 4"]
    assert len(structured_client.calls) == 4

    for call in structured_client.calls:
        parts = call["contents"][0].parts
        audio_parts = [p for p in parts if getattr(p, "inline_data", None) and p.inline_data.mime_type == "audio/mp3"]
        assert len(audio_parts) == 1


def test_video_list_input_batches_turns_one_video_per_turn(monkeypatch, structured_client):
    vid_1 = SimpleNamespace(tag="video_1", audio=_make_audio(freq=220.0))
    vid_2 = SimpleNamespace(tag="video_2", audio=_make_audio(freq=440.0))
    serialize_calls = []

    def fake_serialize_video(video_obj, *args, **kwargs):
        serialize_calls.append(video_obj.tag)
        payload = f"mp4-{video_obj.tag}".encode("utf-8")
        if kwargs.get("return_grounding_meta"):
            return payload, "video/mp4", video_obj.audio, 0.0
        return payload, "video/mp4"

    monkeypatch.setattr(gemini_nodes.SSL_GeminiTextPrompt, "_serialize_video", staticmethod(fake_serialize_video))

    structured_client.calls.clear()
    structured_client.responses = [[("final", "Mapped 1")], [("final", "Mapped 2")]]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    cfg_1 = gemini_nodes.SSL_GeminiVideoConfig.execute(
        video=vid_1,
        fps=2,
        timestamp_grounding={"timestamp_grounding": "dsp_timeline", "clock_origin": "source_media"},
    )[0]
    cfg_2 = gemini_nodes.SSL_GeminiVideoConfig.execute(
        video=vid_2,
        fps=2,
        timestamp_grounding={"timestamp_grounding": "dsp_timeline", "clock_origin": "source_media"},
    )[0]

    args_mapped = _execute_kwargs(_config())
    args_mapped["video"] = [cfg_1, cfg_2]
    out_mapped = gemini_nodes.SSL_GeminiTextPrompt.execute(**args_mapped)

    assert out_mapped[0] == ["Mapped 1", "Mapped 2"]
    assert serialize_calls == ["video_1", "video_2"]
    assert len(structured_client.calls) == 2
    for idx, expected_bytes in enumerate((b"mp4-video_1", b"mp4-video_2")):
        parts = structured_client.calls[idx]["contents"][0].parts
        video_parts = [p for p in parts if getattr(p, "inline_data", None) and p.inline_data.mime_type == "video/mp4"]
        assert len(video_parts) == 1
        assert video_parts[0].inline_data.data == expected_bytes

    serialize_calls.clear()
    structured_client.calls.clear()
    structured_client.responses = [[("final", "Inner 1")], [("final", "Inner 2")]]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    inner_cfg = gemini_nodes.SSL_GeminiVideoConfig.execute(video=[vid_1, vid_2], fps=2)[0]

    args_inner = _execute_kwargs(_config())
    args_inner["video"] = inner_cfg
    out_inner = gemini_nodes.SSL_GeminiTextPrompt.execute(**args_inner)

    assert out_inner[0] == ["Inner 1", "Inner 2"]
    assert serialize_calls == ["video_1", "video_2"]
    assert len(structured_client.calls) == 2
    for idx, expected_bytes in enumerate((b"mp4-video_1", b"mp4-video_2")):
        parts = structured_client.calls[idx]["contents"][0].parts
        video_parts = [p for p in parts if getattr(p, "inline_data", None) and p.inline_data.mime_type == "video/mp4"]
        assert len(video_parts) == 1
        assert video_parts[0].inline_data.data == expected_bytes


def test_gemini_3_5_flash_thinking_config_and_cache_fingerprint(structured_client):
    args = _execute_kwargs(_config())
    args.update(
        model="gemini-3.5-flash",
        thinking_level="low",
        thinking_budget=2048,
        temperature=0.8,
        use_seed=True,
        seed=42,
    )
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    sent = structured_client.calls[-1]["config"]
    assert sent.thinking_config.thinking_level.value == "LOW"
    assert sent.thinking_config.thinking_budget is None
    assert sent.temperature == 0.8

    args["thinking_budget"] = 8192
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert len(structured_client.calls) == 1

    args.update(thinking_level="None", thinking_budget=4096, include_thoughts=False)
    gemini_nodes.SSL_GeminiTextPrompt.execute(**args)
    assert structured_client.calls[-1]["config"].thinking_config is None


def test_subsecond_timestamp_grounding_contract(monkeypatch, structured_client):
    ts = gemini_nodes.timestamp_grounding
    for node_cls in (gemini_nodes.SSL_GeminiVideoConfig, gemini_nodes.SSL_GeminiAudioConfig):
        schema = node_cls.define_schema()
        schema.validate()
        assert node_cls.INPUT_TYPES()
        for inp in schema.inputs:
            items = inp.get_all() if hasattr(inp, "get_all") else [inp]
            assert all(getattr(item, "tooltip", None) for item in items)
        assert all(getattr(out, "tooltip", None) for out in schema.outputs)

    # 1. Adversarial DSP checks: 95%-duty monologue, low male + bass BGM, post-explosion whisper,
    # reverberant gunshot rejected from S:, 350ms multi-turn separation, t=0.000s & 8kHz hits, NaN/DC/R=-L
    sr = 16000
    t5 = torch.arange(int(sr * 5.0), dtype=torch.float32) / sr
    harmonic_voice = sum((0.22 / h) * torch.sin(2 * torch.pi * 95.0 * h * t5) for h in range(1, 14))

    w_monologue = torch.zeros((1, t5.numel()))
    w_monologue[0, (t5 >= 0.10) & (t5 <= 4.85)] = harmonic_voice[(t5 >= 0.10) & (t5 <= 4.85)]
    anc_mono = ts.extract_acoustic_anchors(w_monologue, sr)
    assert len(anc_mono["speech_intervals_sec"]) == 1
    assert abs(anc_mono["speech_intervals_sec"][0][0] - 0.10) < 0.03

    w_bass = 0.45 * torch.sin(2 * torch.pi * 65.0 * t5) + 0.35 * torch.sin(2 * torch.pi * 110.0 * t5)
    w_bass_sp = w_bass.unsqueeze(0).clone()
    w_bass_sp[0, (t5 >= 1.13) & (t5 <= 2.67)] += harmonic_voice[(t5 >= 1.13) & (t5 <= 2.67)]
    anc_bass = ts.extract_acoustic_anchors(w_bass_sp, sr)
    assert any(abs(s - 1.13) < 0.05 and abs(e - 2.67) < 0.05 for s, e in anc_bass["speech_intervals_sec"])

    t7 = torch.arange(int(sr * 7.0), dtype=torch.float32) / sr
    torch.manual_seed(42)
    w_dyn = torch.zeros((1, t7.numel()))
    exp_mask = (t7 >= 0.50) & (t7 <= 0.80)
    w_dyn[0, exp_mask] = torch.randn(int(exp_mask.sum())) * torch.exp(-(t7[exp_mask] - 0.50) / 0.055)
    whisp_mask = (t7 >= 3.17) & (t7 <= 5.43)
    whisp_sig = sum((0.008 / h) * torch.sin(2 * torch.pi * 180.0 * h * t7[whisp_mask]) for h in range(1, 10))
    w_dyn[0, whisp_mask] = whisp_sig
    anc_dyn = ts.extract_acoustic_anchors(w_dyn, sr)
    assert any(abs(s - 3.17) < 0.05 for s, _ in anc_dyn["speech_intervals_sec"])
    assert not any(s < 1.0 for s, _ in anc_dyn["speech_intervals_sec"])
    assert any(abs(tr - 0.50) < 0.04 for tr in anc_dyn["transients_sec"])

    # Out-of-phase stereo (R = -L) + single NaN/Inf sample + t=0.000s hit + 8 turns w/ 350ms pauses + 16 rapid clicks
    t10 = torch.arange(int(sr * 10.0), dtype=torch.float32) / sr
    ch_l = torch.zeros_like(t10)
    ch_l[:160] = 0.85 * torch.randn(160)  # t = 0.000s opening transient
    for turn_i in range(8):
        s_t = 0.40 + turn_i * 1.10
        e_t = s_t + 0.75  # 350 ms silence gap to next turn
        m = (t10 >= s_t) & (t10 <= e_t)
        ch_l[m] = sum((0.20 / h) * torch.sin(2 * torch.pi * 150.0 * h * t10[m]) for h in range(1, 10))
    stereo_inv = torch.stack([ch_l, -ch_l], dim=0)
    stereo_inv[0, 500] = float("nan")
    stereo_inv[1, 501] = float("inf")
    anc_turns = ts.extract_acoustic_anchors(stereo_inv, sr, max_events_per_min=0)
    assert len(anc_turns["speech_intervals_sec"]) == 8
    assert any(tr <= 0.020 for tr in anc_turns["transients_sec"])

    # 2. Exterior letterbox HUD (0% scene occlusion), 0ms center playhead peak visibility, & <1000px spike max-pooling
    base_img = torch.full((4, 144, 256, 3), 0.42, dtype=torch.float32)
    imp_wave = torch.zeros((1, sr * 2), dtype=torch.float32)
    imp_wave[0, sr : sr + 32] = 0.95  # 2 ms impulse at t = 1.000s
    env = ts.compute_audio_envelope_1khz({"waveform": imp_wave + 0.05, "sample_rate": sr})
    assert env is not None and float(env[:500].max()) == 0.0 and float(env[1000]) > 0.8
    hud_top = ts.render_timestamp_hud(base_img, [0.85, 0.95, 1.00, 1.10], [0, 1, 2, 3], env, placement="top_letterbox")
    hud_h = hud_top.shape[1] - base_img.shape[1]
    assert hud_h > 0 and hud_h % 2 == 0
    assert torch.equal(hud_top[:, hud_h:, :, :], base_img)  # 100% of original scene pixels untouched
    # On frame 2 (t = 1.000s), center playhead must NOT erase the cyan/amber waveform peak; on all 4 frames (<1000px wide), peak stays visible
    for f_i in range(4):
        banner = hud_top[f_i, :hud_h, :, :]
        cyan_or_amber = ((banner[..., 1] > 0.55) & (banner[..., 2] < 0.30)) | ((banner[..., 2] > 0.85) & (banner[..., 0] < 0.40))
        assert bool(cyan_or_amber.any())

    # 3. Audio-only PyAV MP4 decode (zero get_components() calls in unpadded dsp_timeline), padding calibration,
    # stream label preservation ([VIDEO AUDIO] + [AUDIO 1..3]), colon+suffix offset parser, & strict ASR error propagation
    assert ts.parse_offset_seconds("01:02.340s") == pytest.approx(62.340)

    get_comp_calls = {"count": 0}
    real_mp4_buf = gemini_nodes.BytesIO()
    container = gemini_nodes.av.open(real_mp4_buf, mode="w", format="mp4")
    v_stream = container.add_stream("h264", rate=24)
    v_stream.width, v_stream.height, v_stream.pix_fmt = 64, 64, "yuv420p"
    a_stream = container.add_stream("aac", rate=sr, layout="mono")
    for fi in range(90):  # 3.75s @ 24 fps
        vf = gemini_nodes.av.VideoFrame.from_ndarray(gemini_nodes.np.full((64, 64, 3), 80, dtype=gemini_nodes.np.uint8), format="rgb24")
        for pkt in v_stream.encode(vf):
            container.mux(pkt)
    for pkt in v_stream.encode(None):
        container.mux(pkt)
    af_arr = gemini_nodes.np.ascontiguousarray(w_monologue[:, : int(sr * 3.75)].numpy())
    af = gemini_nodes.av.AudioFrame.from_ndarray(af_arr, format="flt", layout="mono")
    af.sample_rate = sr
    af.pts = 0
    for pkt in a_stream.encode(af):
        container.mux(pkt)
    for pkt in a_stream.encode(None):
        container.mux(pkt)
    container.close()
    real_mp4_bytes = real_mp4_buf.getvalue()

    def counted_get_components():
        get_comp_calls["count"] += 1
        return gemini_nodes.Types.VideoComponents(
            images=torch.full((90, 64, 64, 3), 0.3, dtype=torch.float32),
            audio={"waveform": w_monologue[:, : int(sr * 3.75)], "sample_rate": sr},
            frame_rate=24,
        )

    stream_video = SimpleNamespace(
        get_components=counted_get_components,
        get_duration=lambda: 3.75,
        get_bit_depth=lambda: None,
        get_color_space=lambda: None,
        save_to=lambda buf, **kw: buf.write(real_mp4_bytes),
    )

    # Unpadded dsp_timeline (via native V3 DynamicCombo dict) must decode audio directly from MP4 bytes with ZERO get_components() calls
    vid_dsp_only = gemini_nodes.SSL_GeminiVideoConfig.execute(
        stream_video,
        4,
        pad_at_start=False,
        timestamp_grounding={"timestamp_grounding": "dsp_timeline", "speech_snr_db": 10.0},
    )[0]
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    structured_client.responses = [[("final", "dsp-stream-ok")]]
    res_dsp = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **{**_execute_kwargs(_config()), "model": "gemini-3.5-flash", "video": vid_dsp_only}
    )
    assert res_dsp[0] == "dsp-stream-ok"
    assert get_comp_calls["count"] == 0
    assert "[ACOUSTIC TIMELINE ANCHORS SS.mmm]" in structured_client.calls[-1]["contents"][0].parts[1].text

    # Multi-stream label preservation across [VIDEO AUDIO] and [AUDIO 1..3] when AUDIO 2 has zero words
    ref_txt = ts.build_grounding_reference_text(
        has_hud=True,
        pad_offset_sec=0.750,
        clock_origin="source_media",
        video_dsp_anchors={"speech_intervals_sec": [(0.120, 0.980)], "transients_sec": []},
        audio_dsp_anchors=[
            {"speech_intervals_sec": [(0.200, 0.800)], "transients_sec": []},
            {"speech_intervals_sec": [], "transients_sec": [0.450]},
            {"speech_intervals_sec": [(1.100, 1.900)], "transients_sec": []},
        ],
        video_asr_words=[{"word": "vidword", "start": 0.125, "end": 0.610, "speaker": "spk_1"}],
        audio_asr_words=[
            [{"word": "clipone", "start": 0.210, "end": 0.790, "speaker": ""}],
            [],
            [{"word": "clipthree", "start": 1.120, "end": 1.880, "speaker": "spk_2"}],
        ],
    )
    assert "[START PADDING CALIBRATION]" in ref_txt and "+0.750s" in ref_txt
    assert "[VIDEO AUDIO] W: 00.125-00.610(spk_1):vidword" in ref_txt
    assert "[AUDIO 1] W: 00.210-00.790:clipone" in ref_txt
    assert "[AUDIO 3] W: 01.120-01.880(spk_2):clipthree" in ref_txt

    # Explicit ASR failure must return a clear error and never poison local _cache or remote _context_cache
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._transcription_cache.clear()
    monkeypatch.setattr(
        ts,
        "transcribe_audio_word_timestamps",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("ASR quota exceeded")),
    )
    aud_asr_cfg = gemini_nodes.SSL_GeminiAudioConfig.execute(
        format="wav", timestamp_grounding="asr_word_timestamps", audio_inputs={"audio_1": _make_audio()}
    )[0]
    err_out = gemini_nodes.SSL_GeminiTextPrompt.execute(
        **{**_execute_kwargs(_config()), "model": "gemini-3.5-flash", "use_seed": True, "seed": 99, "audio": aud_asr_cfg}
    )
    assert "Error computing timestamp grounding: ASR quota exceeded" in err_out[0]
    assert len(gemini_nodes.SSL_GeminiTextPrompt._cache) == 0




