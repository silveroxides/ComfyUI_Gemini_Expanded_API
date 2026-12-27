import base64
import hashlib
import json
import threading
from io import BytesIO
from types import SimpleNamespace

import google.auth
import pytest
import torch
from PIL import Image

from custom_nodes.ComfyUI_Gemini_Expanded_API import interactions_nodes
from custom_nodes.ComfyUI_Gemini_Expanded_API.response_schema import SSL_GeminiResponseSchema, default_state, default_entry


@pytest.fixture
def mock_interactions_client(monkeypatch):
    node = interactions_nodes.SSL_GeminiInteractionsTextPrompt
    for cache in (node._cache, node._client_cache, node._seed_map_cache):
        cache.clear()

    captured = SimpleNamespace(calls=[], clients=[], responses=[], on_client=None)

    class FakeInteractions:
        def create(self, **kwargs):
            captured.calls.append(kwargs)
            resp = captured.responses.pop(0) if captured.responses else {"text": "default response", "id": "int_default_123"}
            if callable(resp):
                resp = resp()
            if isinstance(resp, Exception):
                raise resp

            steps = []
            if "thoughts" in resp:
                steps.append(SimpleNamespace(
                    type="thought",
                    summary=[SimpleNamespace(type="text", text=resp["thoughts"])],
                    text="",
                ))
            if "steps" in resp:
                steps.extend(resp["steps"])
            elif "text" in resp:
                steps.append(SimpleNamespace(
                    type="model_output",
                    content=[SimpleNamespace(type="text", text=resp["text"])],
                ))

            out_img = None
            if "image_data" in resp:
                out_img = SimpleNamespace(
                    type="image",
                    data=resp["image_data"],
                    mime_type=resp.get("image_mime", "image/png"),
                )

            return SimpleNamespace(
                id=resp.get("id", "int_123"),
                status=resp.get("status", "completed"),
                errors=resp.get("errors", None),
                output_text=resp.get("text", ""),
                output_image=out_img,
                steps=steps,
                usage=SimpleNamespace(total_cached_tokens=resp.get("cached_tokens", 0)) if "cached_tokens" in resp else None,
            )

    class FakeClient:
        def __init__(self, **kwargs):
            captured.clients.append(kwargs)
            if captured.on_client:
                captured.on_client()
            self.interactions = FakeInteractions()

    tmp_store = {"last_interaction_id": "", "sessions": []}
    monkeypatch.setattr(interactions_nodes.GeminiInteractionsStoreManager, "load", lambda: json.loads(json.dumps(tmp_store)))
    def fake_save(d):
        tmp_store.clear()
        tmp_store.update(json.loads(json.dumps(d)))
    monkeypatch.setattr(interactions_nodes.GeminiInteractionsStoreManager, "save", fake_save)

    monkeypatch.setattr(interactions_nodes.genai, "Client", FakeClient)
    yield captured
    for cache in (node._cache, node._client_cache, node._seed_map_cache):
        cache.clear()


def _config(**overrides):
    config = {
        "api_key": "test_api_key",
        "api_version": "v1beta",
        "use_vertexai_env": False,
        "vertexai_express": False,
        "vertexai_project": "",
        "vertexai_location": "",
        "google_application_credentials": "",
    }
    config.update(overrides)
    return config


def _execute_kwargs(config=None, **overrides):
    kwargs = {
        "config": config or _config(),
        "prompt": "test prompt",
        "system_instruction": "test system instruction",
        "model": "gemini-2.5-flash",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 128,
        "include_images": False,
        "aspect_ratio": "None",
        "bypass_mode": "None",
        "thinking_budget": 0,
        "use_proxy": False,
        "proxy_host": "127.0.0.1",
        "proxy_port": 7890,
        "use_seed": False,
        "seed": 0,
        "timeout": 30,
        "include_thoughts": False,
        "thinking_level": "None",
        "media_resolution": "unspecified",
        "retry_pattern": "",
        "max_retries": 3,
        "timeout_fallback_text": "",
        "image_size": "None",
        "store": "new",
        "previous_interaction_id": "",
        "engine": "interactions",
        "video": None,
        "image_inputs": None,
        "response_schema": None,
    }
    kwargs.update(overrides)
    return kwargs


class FakeVideo:
    def __init__(self, data):
        self.data = data
        self.save_calls = []

    def save_to(self, buffer, format, codec):
        self.save_calls.append((format, codec))
        buffer.write(self.data)


def test_interactions_define_schema():
    schema = interactions_nodes.SSL_GeminiInteractionsTextPrompt.define_schema()
    assert schema.node_id == "SSL_GeminiInteractionsTextPrompt"
    assert schema.category == "API/Gemini/Interactions"
    input_names = [i.id for i in schema.inputs]
    assert "store" in input_names
    assert "previous_interaction_id" in input_names
    assert "engine" in input_names
    assert "response_schema" in input_names
    assert "image_inputs" in input_names

    engine_input = next(i for i in schema.inputs if i.id == "engine")
    assert engine_input.options == ["interactions", "generate_content"]
    assert engine_input.default == "interactions"

    model_input = next(i for i in schema.inputs if i.id == "model")
    assert model_input.default == "gemini-helium"
    for present_model in ("gemini-helium", "gemini-4-neon", "gemini-nano-banana-3"):
        assert present_model in model_input.options
    for removed_model in (
        "gemini-4-argon",
        "gemini-4-argon-cyber-permissive",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ):
        assert removed_model not in model_input.options

    image_size_input = next(i for i in schema.inputs if i.id == "image_size")
    assert "8K" in image_size_input.options

    store_input = next(i for i in schema.inputs if i.id == "store")
    assert store_input.options == ["new", "previous", "manual", "custom", "disabled"]
    assert store_input.default == "new"

    output_names = [o.id for o in schema.outputs]
    assert output_names == ["text", "image", "final_actual_seed", "structured_output", "thoughts", "interaction_id"]


def test_interactions_api_key_config_node():
    schema = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.define_schema()
    assert schema.node_id == "SSL_GeminiInteractionsAPIKeyConfig"
    assert schema.category == "API/Gemini/Interactions"

    output = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.execute(
        api_key="secret123",
        api_version="v1beta",
        use_vertexai_env=False,
        vertexai_express=True,
    )
    config = output[0]
    assert config["api_key"] == "secret123"
    assert config["api_version"] == "v1beta"
    assert config["vertexai_express"] is True


def test_basic_text_generation(mock_interactions_client):
    mock_interactions_client.responses = [{"text": "Hello world!", "id": "int_abc_123"}]
    args = _execute_kwargs()
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Hello world!"  # text
    assert output[5] == "int_abc_123"   # interaction_id
    assert len(mock_interactions_client.calls) == 1

    call = mock_interactions_client.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert call["input"] == "test prompt"
    assert call["system_instruction"] == "test system instruction"
    assert call["store"] is True
    assert "safety_settings" in call
    assert len(call["safety_settings"]) == 9
    assert {s["type"] for s in call["safety_settings"]} == set(interactions_nodes.SSL_GeminiInteractionsTextPrompt.CORE_HARM_CATEGORIES)
    assert all(s["threshold"] == "block_none" for s in call["safety_settings"])


def test_multimodal_image_input(mock_interactions_client):
    mock_interactions_client.responses = [{"text": "Found a square in image", "id": "int_img_1"}]
    image_tensor = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    args = _execute_kwargs(
        image_inputs={"image_1": image_tensor},
        prompt="Describe this image",
        media_resolution="high",
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Found a square in image"
    call = mock_interactions_client.calls[0]
    assert isinstance(call["input"], list)
    assert len(call["input"]) == 2
    img_item = call["input"][0]
    assert img_item["type"] == "image"
    assert img_item["mime_type"] == "image/png"
    assert isinstance(img_item["data"], BytesIO)
    assert img_item["data"].tell() == 0
    assert len(img_item["data"].getvalue()) > 0
    assert img_item["resolution"] == "high"

    from google.genai._gaos.types.interactions.imagecontent import ImageContent
    validated_img = ImageContent(**img_item)
    assert isinstance(validated_img.data, str)
    assert len(validated_img.data) > 0
    text_item = call["input"][1]
    assert text_item["type"] == "text"
    assert text_item["text"] == "Describe this image"


def test_multimodal_video_input(mock_interactions_client):
    mock_interactions_client.responses = [{"text": "Found motion in video", "id": "int_vid_1"}]
    video_data = b"fake mp4 video bytes"
    args = _execute_kwargs(
        video={"video": FakeVideo(video_data), "fps": 2, "pad_at_start": False, "duration_aware_padding": False},
        prompt="What happened in the video?",
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Found motion in video"
    call = mock_interactions_client.calls[0]
    assert isinstance(call["input"], list)
    assert len(call["input"]) == 2
    vid_item = call["input"][0]
    assert vid_item["type"] == "video"
    assert vid_item["mime_type"] == "video/mp4"
    assert isinstance(vid_item["data"], BytesIO)
    assert vid_item["data"].getvalue() == video_data

    from google.genai._gaos.types.interactions.videocontent import VideoContent
    validated_vid = VideoContent(**vid_item)
    assert base64.b64decode(validated_vid.data) == video_data


def test_multimodal_image_and_video_ordering(mock_interactions_client):
    mock_interactions_client.responses = [{"text": "Found image and video", "id": "int_both_1"}]
    video_data = b"fake video bytes"
    image_tensor = torch.zeros(1, 16, 16, 3)
    args = _execute_kwargs(
        video={"video": FakeVideo(video_data), "fps": 2, "pad_at_start": False, "duration_aware_padding": False},
        image_inputs={"image_1": image_tensor},
        prompt="Describe image and video",
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert output[0] == "Found image and video"
    call = mock_interactions_client.calls[0]
    items = call["input"]
    assert len(items) == 3
    assert items[0]["type"] == "image"
    assert items[1]["type"] == "video"
    assert items[2]["type"] == "text"


def test_structured_output_with_schema(mock_interactions_client):
    schema = {
        "type": "object",
        "properties": {"animal": {"type": "string"}, "count": {"type": "integer"}},
        "required": ["animal", "count"],
    }
    mock_interactions_client.responses = [{"text": '{"animal": "cat", "count": 3}', "id": "int_struct_1"}]
    args = _execute_kwargs(response_schema=schema)
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == '{"animal": "cat", "count": 3}'
    assert output[3] == '{"animal": "cat", "count": 3}'  # structured_output
    call = mock_interactions_client.calls[0]
    assert "response_format" in call
    assert call["response_format"] == [
        {"type": "text", "mime_type": "application/json", "schema": schema}
    ]


def test_image_generation(mock_interactions_client, monkeypatch):
    called_with = []
    fake_img = torch.zeros((1, 16, 16, 3), dtype=torch.float32)

    def fake_generate(**kwargs):
        called_with.append(kwargs)
        return interactions_nodes.IO.NodeOutput("Generated an image", fake_img, 0, "", "")

    monkeypatch.setattr(interactions_nodes.SSL_GeminiTextPrompt, "execute", fake_generate)

    args = _execute_kwargs(
        model="gemini-3.1-flash-image",
        include_images=True,
        aspect_ratio="16:9",
        image_size="1K",
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Generated an image"
    image_tensor = output[1]
    assert torch.is_tensor(image_tensor)
    assert image_tensor.shape == (1, 16, 16, 3)
    assert output[5] == ""  # interaction_id is empty for rerouted image models
    assert len(called_with) == 1
    assert called_with[0]["model"] == "gemini-3.1-flash-image"
    assert called_with[0]["include_images"] is True
    assert called_with[0]["aspect_ratio"] == "16:9"
    assert called_with[0]["image_size"] == "1K"


def test_thinking_and_thoughts_extraction(mock_interactions_client):
    mock_interactions_client.responses = [{
        "text": "42 is the answer",
        "thoughts": "I need to calculate the answer carefully.",
        "id": "int_think_1",
    }]

    args = _execute_kwargs(
        model="gemini-3.8-flash",
        thinking_level="high",
        include_thoughts=True,
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "42 is the answer"
    assert output[4] == "I need to calculate the answer carefully."

    call = mock_interactions_client.calls[0]
    assert call["generation_config"]["thinking_level"] == "high"
    assert call["generation_config"]["thinking_summaries"] == "auto"


def test_interactions_gemini_4_argon_thinking(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "argon 1", "thoughts": "think 1", "id": "int_argon_1"},
        {"text": "argon 2", "thoughts": "think 2", "id": "int_argon_2"},
    ]

    # gemini-4-argon defaults to medium thinking level
    args1 = _execute_kwargs(
        model="gemini-4-argon",
        thinking_level="None",
        include_thoughts=True,
    )
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args1)
    call1 = mock_interactions_client.calls[0]
    assert call1["model"] == "gemini-4-argon"
    assert call1["generation_config"]["thinking_level"] == "medium"
    assert call1["generation_config"]["thinking_summaries"] == "auto"

    # gemini-4-argon-cyber-permissive defaults to high thinking level
    args2 = _execute_kwargs(
        model="gemini-4-argon-cyber-permissive",
        thinking_level="None",
        include_thoughts=True,
    )
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args2)
    call2 = mock_interactions_client.calls[1]
    assert call2["model"] == "gemini-4-argon-cyber-permissive"
    assert call2["generation_config"]["thinking_level"] == "high"


def test_interactions_gemini_4_argon_rejects_minimal():
    with pytest.raises(ValueError, match="gemini-4-argon thinking_level"):
        interactions_nodes.SSL_GeminiInteractionsTextPrompt._resolve_gemini_3_7_thinking_level(
            "minimal", interactions_nodes.SSL_GeminiInteractionsTextPrompt.GEMINI_4_ARGON
        )
    with pytest.raises(ValueError, match="gemini-4-argon-cyber-permissive thinking_level"):
        interactions_nodes.SSL_GeminiInteractionsTextPrompt._resolve_gemini_3_7_thinking_level(
            "minimal", interactions_nodes.SSL_GeminiInteractionsTextPrompt.GEMINI_4_ARGON_CYBER_PERMISSIVE
        )


def test_multi_turn_chaining(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Turn 1 answer", "id": "int_turn_1"},
        {"text": "Turn 2 answer", "id": "int_turn_2"},
    ]

    # First turn
    args1 = _execute_kwargs(prompt="First message", store="new")
    out1 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args1)
    id1 = out1[5]
    assert id1 == "int_turn_1"
    assert mock_interactions_client.calls[0].get("previous_interaction_id") is None

    # Second turn continuing first via manual ID
    args2 = _execute_kwargs(prompt="Follow-up message", previous_interaction_id=id1, store="manual")
    out2 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args2)
    assert out2[0] == "Turn 2 answer"
    assert out2[5] == "int_turn_2"
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "int_turn_1"


def test_vertexai_enterprise_auth(mock_interactions_client, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    config = _config(use_vertexai_env=True)
    args = _execute_kwargs(config=config)
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    client_args = mock_interactions_client.clients[0]
    assert client_args.get("enterprise") is True
    assert client_args.get("project") == "test-project"
    assert client_args.get("location") == "us-central1"


def test_vertexai_express_auth(mock_interactions_client):
    config = _config(vertexai_express=True, api_key="my_express_key")
    args = _execute_kwargs(config=config)
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    client_args = mock_interactions_client.clients[0]
    assert client_args.get("enterprise") is True
    assert client_args.get("api_key") == "my_express_key"


def test_local_cache_hit_on_same_seed(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Cached response", "id": "int_cache_1"},
    ]

    args = _execute_kwargs(use_seed=True, seed=42)
    out1 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert out1[0] == "Cached response"
    assert len(mock_interactions_client.calls) == 1

    # Second call with same seed and params should hit local cache
    out2 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert out2[0] == "Cached response"
    assert len(mock_interactions_client.calls) == 1


def test_retry_pattern_triggers_retry(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Please retry me", "id": "int_r1"},
        {"text": "Final good answer", "id": "int_r2"},
    ]

    args = _execute_kwargs(
        retry_pattern="retry me",
        max_retries=2,
        use_seed=True,
        seed=100,
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Final good answer"
    assert len(mock_interactions_client.calls) == 2


def test_timeout_fallback(mock_interactions_client, monkeypatch):
    closed = {"count": 0}
    retry_cfg = SimpleNamespace(strategy="attempt-count-backoff", max_retries=3, retry_connection_errors=True)

    class FakeHttpClient:
        def close(self):
            closed["count"] += 1

    def slow_create(**kwargs):
        import time
        time.sleep(1.0)
        return SimpleNamespace(id="slow", output_text="slow")

    class SlowInteractions:
        def __init__(self):
            self.sdk_configuration = SimpleNamespace(timeout_ms=None, retry_config=retry_cfg, client=FakeHttpClient())

        def create(self, **kwargs):
            return slow_create(**kwargs)

    class SlowClient:
        def __init__(self, **kwargs):
            self._api_client = SimpleNamespace(_httpx_client=FakeHttpClient())
            self.interactions = SlowInteractions()
            self._interactions = self.interactions

    monkeypatch.setattr(interactions_nodes.genai, "Client", SlowClient)
    args = _execute_kwargs(timeout=0.1, timeout_fallback_text="Custom timeout message")
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Custom timeout message"
    assert retry_cfg.strategy == "none"
    assert retry_cfg.max_retries == 0
    assert closed["count"] >= 1
    assert len(interactions_nodes.SSL_GeminiInteractionsTextPrompt._client_cache) == 0


def test_interactions_api_key_config_with_cache():
    output = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.execute(
        api_key="secret123",
        api_version="v1beta",
        use_vertexai_env=False,
        vertexai_express=False,
        use_cache=True,
        cache_ttl_minutes=120,
        cache_seed=999,
    )
    config = output[0]
    assert config["use_cache"] is True
    assert config["cache_ttl_minutes"] == 120
    assert config["cache_seed"] == 999


def test_caching_with_cache_seed_and_usage(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Cached response", "id": "int_cache_hit_1", "cached_tokens": 4096},
    ]

    config = _config(use_cache=True, cache_seed=777)
    args = _execute_kwargs(config=config, use_seed=True, seed=123)
    out1 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert out1[0] == "Cached response"
    assert out1[2] == 777  # actual_seed matches cache_seed when use_cache=True
    assert len(mock_interactions_client.calls) == 1
    assert mock_interactions_client.calls[0]["generation_config"]["seed"] == 777

    # Second call with identical params hits local result cache
    out2 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert out2[0] == "Cached response"
    assert out2[2] == 777
    assert len(mock_interactions_client.calls) == 1


def test_interactions_store_node(mock_interactions_client):
    schema = interactions_nodes.SSL_GeminiInteractionsStore.define_schema()
    assert schema.node_id == "SSL_GeminiInteractionsStore"
    assert schema.category == "API/Gemini/Interactions"

    # Initially empty
    out = interactions_nodes.SSL_GeminiInteractionsStore.execute(clear_history=False)
    assert "No interactions stored" in out[0]
    assert out[1] == ""

    # Record some sessions
    interactions_nodes.GeminiInteractionsStoreManager.record_interaction("int_test_1", "gemini-2.5-flash")
    interactions_nodes.GeminiInteractionsStoreManager.record_interaction("int_test_1", "gemini-2.5-flash")
    interactions_nodes.GeminiInteractionsStoreManager.record_interaction("int_test_2", "gemini-3.8-flash")

    out2 = interactions_nodes.SSL_GeminiInteractionsStore.execute(clear_history=False, limit=5)
    table, last_id = out2[0], out2[1]
    assert "int_test_2" in table
    assert "gemini-3.8-flash" in table
    assert last_id == "int_test_2"

    # Test clear_history
    out3 = interactions_nodes.SSL_GeminiInteractionsStore.execute(clear_history=True)
    assert out3[0] == "History cleared."
    assert out3[1] == ""
    assert interactions_nodes.GeminiInteractionsStoreManager.get_last_interaction_id() == ""


def test_auto_store_and_continue_interaction(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Turn 1 answer", "id": "int_turn_1"},
        {"text": "Turn 2 answer", "id": "int_turn_2"},
        {"text": "Turn 3 fresh", "id": "int_turn_3"},
        {"text": "Turn 4 disabled", "id": "int_turn_4"},
    ]

    # First turn: store="new" -> creates new interaction and stores it
    args1 = _execute_kwargs(prompt="First message", store="new", previous_interaction_id="")
    out1 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args1)
    assert out1[0] == "Turn 1 answer"
    assert out1[5] == "int_turn_1"
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    assert mock_interactions_client.calls[0]["store"] is True
    assert interactions_nodes.GeminiInteractionsStoreManager.get_last_interaction_id() == "int_turn_1"

    # Second turn: store="previous" -> auto-continues with int_turn_1 from store
    args2 = _execute_kwargs(prompt="Second message", store="previous", previous_interaction_id="")
    out2 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args2)
    assert out2[0] == "Turn 2 answer"
    assert out2[5] == "int_turn_2"
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "int_turn_1"
    assert interactions_nodes.GeminiInteractionsStoreManager.get_last_interaction_id() == "int_turn_2"

    # Third turn: store="new" -> starts fresh interaction even though store has int_turn_2
    args3 = _execute_kwargs(prompt="Third message", store="new", previous_interaction_id="ignored_id")
    out3 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args3)
    assert out3[0] == "Turn 3 fresh"
    assert out3[5] == "int_turn_3"
    assert "previous_interaction_id" not in mock_interactions_client.calls[2]
    assert interactions_nodes.GeminiInteractionsStoreManager.get_last_interaction_id() == "int_turn_3"

    # Fourth turn: store="disabled" -> does not continue and sets store=False
    args4 = _execute_kwargs(prompt="Fourth message", store="disabled", previous_interaction_id="ignored_id")
    out4 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args4)
    assert out4[0] == "Turn 4 disabled"
    assert "previous_interaction_id" not in mock_interactions_client.calls[3]
    assert mock_interactions_client.calls[3]["store"] is False
    assert interactions_nodes.GeminiInteractionsStoreManager.get_last_interaction_id() == "int_turn_3"


def test_expired_interaction_fallback(mock_interactions_client):
    # First call with expired ID fails with 404/not found, then retry succeeds with new interaction
    mock_interactions_client.responses = [
        RuntimeError("404: Interaction not found or expired"),
        {"text": "Fresh interaction response", "id": "int_fresh_1"},
    ]

    args = _execute_kwargs(prompt="Continue expired chat", store="manual", previous_interaction_id="int_old_expired")
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Fresh interaction response"
    assert output[5] == "int_fresh_1"
    assert len(mock_interactions_client.calls) == 2
    # First attempt tried expired ID
    assert mock_interactions_client.calls[0]["previous_interaction_id"] == "int_old_expired"
    # Fallback attempt cleared previous_interaction_id
    assert "previous_interaction_id" not in mock_interactions_client.calls[1]


def test_safety_block_error_reporting(mock_interactions_client):
    mock_interactions_client.responses = [{
        "text": "",
        "id": "int_blocked",
        "errors": [SimpleNamespace(code="SAFETY", message="Content was blocked by safety policy")],
        "status": "failed",
    }]

    args = _execute_kwargs()
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0].startswith("API call/processing error:")
    assert "Content was blocked by safety policy" in output[0]


def test_safety_config_node_and_override(mock_interactions_client):
    schema = interactions_nodes.SSL_GeminiInteractionsSafetyConfig.define_schema()
    assert schema.node_id == "SSL_GeminiInteractionsSafetyConfig"
    assert schema.category == "API/Gemini/Interactions"

    # Default execution of safety config produces off + severity
    safety_out = interactions_nodes.SSL_GeminiInteractionsSafetyConfig.execute()
    custom_safety = safety_out[0]
    assert isinstance(custom_safety, list)
    assert len(custom_safety) == 9  # default jailbreak is 'default' so omitted
    assert all(s["threshold"] == "off" for s in custom_safety)
    assert all(s["method"] == "severity" for s in custom_safety)

    # Wire to API key config
    key_config_out = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.execute(
        api_key="test_key",
        api_version="v1beta",
        use_vertexai_env=False,
        vertexai_express=False,
        safety_override=custom_safety,
    )
    config = key_config_out[0]
    assert config["safety_override"] == custom_safety

    # Execute text prompt with this config
    mock_interactions_client.responses = [{"text": "Unrestricted custom response", "id": "int_safe_custom"}]
    args = _execute_kwargs(config=config)
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Unrestricted custom response"
    assert mock_interactions_client.clients[0]["enterprise"] is False
    call = mock_interactions_client.calls[0]
    assert call["safety_settings"] == custom_safety


def test_enterprise_auto_safety_resolution(mock_interactions_client):
    # When vertexai_express or use_vertexai_env is True and no override is given,
    # auto-resolves to 'off' with 'severity'
    mock_interactions_client.responses = [{"text": "Enterprise response", "id": "int_ent_1"}]
    key_config_out = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.execute(
        api_key="test_key",
        api_version="v1beta",
        use_vertexai_env=False,
        vertexai_express=True,
    )
    args = _execute_kwargs(config=key_config_out[0])
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Enterprise response"
    call = mock_interactions_client.calls[0]
    assert "safety_settings" in call
    assert len(call["safety_settings"]) == 9
    assert all(s["threshold"] == "off" for s in call["safety_settings"])
    assert all(s["method"] == "severity" for s in call["safety_settings"])


def test_standard_auto_safety_resolution(mock_interactions_client):
    # When using consumer API (non-enterprise) and no override is given,
    # auto-resolves to 'block_none' without forcing 'off' (which Google AI Studio rejects)
    mock_interactions_client.responses = [{"text": "Standard response", "id": "int_std_1"}]
    key_config_out = interactions_nodes.SSL_GeminiInteractionsAPIKeyConfig.execute(
        api_key="test_key",
        api_version="v1beta",
        use_vertexai_env=False,
        vertexai_express=False,
    )
    args = _execute_kwargs(config=key_config_out[0])
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert output[0] == "Standard response"
    call = mock_interactions_client.calls[0]
    assert "safety_settings" in call
    assert len(call["safety_settings"]) == 9
    assert all(s["threshold"] == "block_none" for s in call["safety_settings"])
    assert all("method" not in s for s in call["safety_settings"])


def test_interactions_batch_prompts(mock_interactions_client, capsys):
    mock_interactions_client.responses = [
        {"text": "Answer 1", "id": "int_b1"},
        {"text": "Answer 2", "id": "int_b2"},
        {"text": "Answer 3", "id": "int_b3"},
    ]
    args = _execute_kwargs(
        prompt=["Prompt A", "Prompt B", "Prompt C"],
        store="new",
        previous_interaction_id="",
        image_inputs={"image_1": torch.full((1, 2, 2, 3), 0.5)},
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert isinstance(output[0], list)
    assert output[0] == ["Answer 1", "Answer 2", "Answer 3"]
    assert isinstance(output[5], list)
    assert output[5] == ["int_b1", "int_b2", "int_b3"]
    assert len(mock_interactions_client.calls) == 3
    assert len(mock_interactions_client.clients) == 1
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "int_b1"
    assert mock_interactions_client.calls[2]["previous_interaction_id"] == "int_b2"
    captured_out = capsys.readouterr().out
    assert captured_out.count("Prepared Gemini image inputs: image_1=1, total=1") == 1


def test_interactions_interrupt_aborts_in_flight_call(mock_interactions_client, monkeypatch):
    import time
    import comfy.model_management

    started = threading.Event()

    class SlowInteractions:
        def create(self, **kwargs):
            started.set()
            time.sleep(5.0)
            return SimpleNamespace(id="slow", output_text="slow")

    class SlowClient:
        def __init__(self, **kwargs):
            self.interactions = SlowInteractions()

    monkeypatch.setattr(interactions_nodes.genai, "Client", SlowClient)
    interactions_nodes.SSL_GeminiInteractionsTextPrompt._client_cache.clear()
    comfy.model_management.interrupt_current_processing(False)

    def trigger_interrupt():
        started.wait(timeout=2.0)
        time.sleep(0.05)
        comfy.model_management.interrupt_current_processing(True)

    interrupter = threading.Thread(target=trigger_interrupt, daemon=True)
    interrupter.start()

    t0 = time.monotonic()
    with pytest.raises(comfy.model_management.InterruptProcessingException):
        interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(
            **_execute_kwargs(timeout=120)
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    comfy.model_management.interrupt_current_processing(False)


def test_interactions_batch_seeds(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "A1", "id": "i1"},
        {"text": "A2", "id": "i2"},
    ]
    args = _execute_kwargs(prompt=["Prompt 1", "Prompt 2"], use_seed=True, seed=[[501, 999]], store="new")
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert isinstance(output[0], list) and len(output[0]) == 2
    assert output[0] == ["A1", "A2"]
    assert output[2] == [501, 502]
    assert len(mock_interactions_client.calls) == 2
    assert mock_interactions_client.calls[0]["generation_config"]["seed"] == 501
    assert mock_interactions_client.calls[1]["generation_config"]["seed"] == 502
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "i1"
    assert all(fp[10] == 501 for fp in interactions_nodes.SSL_GeminiInteractionsTextPrompt._cache)

    repeat = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert repeat[0] == ["A1", "A2"]
    assert len(mock_interactions_client.calls) == 2


def test_interactions_batch_videos(mock_interactions_client, monkeypatch):
    import inspect
    import sys

    vid_1 = object()
    vid_2 = object()
    payload_map = {
        id(vid_1): b"fake-mp4-video-1",
        id(vid_2): b"fake-mp4-video-2",
    }

    def _fake_serialize_video(video_obj, *args, **kwargs):
        raw = payload_map.get(id(video_obj)) if video_obj is not None else None
        res = (raw, "video/mp4")
        if kwargs.get("return_grounding_meta"):
            return (*res, None, 0.0)
        return res

    def _extract_video_bytes(call_dict):
        out = []
        for it in call_dict.get("input", []):
            if isinstance(it, dict) and it.get("type") == "video":
                data = it.get("data")
                out.append(data.getvalue() if hasattr(data, "getvalue") else data)
        return out

    gemini_mod = sys.modules[interactions_nodes.SSL_GeminiTextPrompt.__module__]
    monkeypatch.setattr(
        interactions_nodes.SSL_GeminiInteractionsTextPrompt,
        "_serialize_video",
        staticmethod(_fake_serialize_video),
    )
    monkeypatch.setattr(
        interactions_nodes.SSL_GeminiTextPrompt,
        "_serialize_video",
        staticmethod(_fake_serialize_video),
    )

    mock_interactions_client.responses = [
        {"text": '{"clip": "VidResp 1"}', "id": "iv1"},
        {"text": '{"clip": "VidResp 2"}', "id": "iv2"},
    ]
    schema_1 = {"type": "object", "properties": {"clip": {"type": "string", "description": "seg1_15.792s"}}}
    schema_2 = {"type": "object", "properties": {"clip": {"type": "string", "description": "seg2_15.083s"}}}
    args = _execute_kwargs(
        prompt="Describe video",
        store="new",
        video=[{"video": vid_1, "fps": 1}, {"video": vid_2, "fps": 1}],
        response_schema=[schema_1, schema_2],
    )
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert isinstance(output[0], list)
    assert output[0] == ['{"clip": "VidResp 1"}', '{"clip": "VidResp 2"}']
    assert output[5] == ["iv1", "iv2"]
    assert len(mock_interactions_client.calls) == 2
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "iv1"
    assert _extract_video_bytes(mock_interactions_client.calls[0]) == [b"fake-mp4-video-1"]
    assert _extract_video_bytes(mock_interactions_client.calls[1]) == [b"fake-mp4-video-2"]
    assert "seg1_15.792s" in str(mock_interactions_client.calls[0].get("response_format"))
    assert "seg2_15.083s" in str(mock_interactions_client.calls[1].get("response_format"))

    video_cfg_cls = gemini_mod.SSL_GeminiVideoConfig
    vcfg_kwargs = {}
    for inp in video_cfg_cls.define_schema().inputs:
        if inp.id == "video":
            continue
        default_val = getattr(inp, "default", None)
        if default_val is None and getattr(inp, "options", None):
            default_val = inp.options[0]
        vcfg_kwargs[inp.id] = default_val
    sig = inspect.signature(video_cfg_cls.execute)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        vcfg_kwargs = {k: v for k, v in vcfg_kwargs.items() if k in sig.parameters}
    nested_video_cfg = video_cfg_cls.execute(video=[vid_1, vid_2], **vcfg_kwargs)[0]

    mock_interactions_client.calls.clear()
    mock_interactions_client.responses = [
        {"text": "NestedVid 1", "id": "niv1"},
        {"text": "NestedVid 2", "id": "niv2"},
    ]
    nested_args = _execute_kwargs(
        prompt="Describe nested video",
        store="new",
        video=nested_video_cfg,
    )
    nested_out = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**nested_args)
    assert nested_out[0] == ["NestedVid 1", "NestedVid 2"]
    assert len(mock_interactions_client.calls) == 2
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "niv1"
    assert _extract_video_bytes(mock_interactions_client.calls[0]) == [b"fake-mp4-video-1"]
    assert _extract_video_bytes(mock_interactions_client.calls[1]) == [b"fake-mp4-video-2"]

    mock_interactions_client.calls.clear()
    mock_interactions_client.responses = [
        {"text": "Manual 1", "id": "m1"},
        {"text": "Manual 2", "id": "m2"},
    ]
    manual_args = _execute_kwargs(
        prompt="Follow up",
        store="manual",
        previous_interaction_id=["prev_a", "prev_b"],
    )
    manual_out = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**manual_args)
    assert manual_out[0] == ["Manual 1", "Manual 2"]
    assert len(mock_interactions_client.calls) == 2
    assert mock_interactions_client.calls[0]["previous_interaction_id"] == "prev_a"
    assert mock_interactions_client.calls[1]["previous_interaction_id"] == "prev_b"


def test_interactions_gemini_4_carbon_and_hydrogen_schema_and_limits():
    schema = interactions_nodes.SSL_GeminiInteractionsTextPrompt.define_schema()
    inputs = {inp.id: inp for inp in schema.inputs}

    for model_id in (
        "gemini-4-carbon",
        "gemini-4-carbon-cyber-permissive",
        "gemini-4-hydrogen",
    ):
        assert model_id in inputs["model"].options
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.THINKING_MODELS
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.GEN3_THINKING_MODELS

    for model_id in ("gemini-4-neon", "gemini-helium"):
        assert model_id in inputs["model"].options
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.THINKING_MODELS
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.GEN3_THINKING_MODELS
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.MEDIA_RES_MODELS
        assert model_id in interactions_nodes.SSL_GeminiInteractionsTextPrompt.GEMINI_4_MODELS

    assert "gemini-nano-banana-3" in interactions_nodes.SSL_GeminiInteractionsTextPrompt.IMAGE_MODELS
    assert (
        interactions_nodes.SSL_GeminiInteractionsTextPrompt.IMAGE_SIZE_BY_SELECTABLE_MODEL["gemini-nano-banana-3"]
        == ("1K", "2K", "4K", "8K")
    )
    assert "8K" in inputs["image_size"].options

    assert "xhigh" in inputs["thinking_level"].options
    assert inputs["max_output_tokens"].max == 1048576
    assert inputs["timeout"].max == 1200


def test_interactions_gemini_4_carbon_and_hydrogen_thinking(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "carbon", "thoughts": "t1", "id": "int_c1"},
        {"text": "carbon cyber", "thoughts": "t2", "id": "int_c2"},
        {"text": "hydrogen", "thoughts": "t3", "id": "int_h1"},
        {"text": "hydrogen xhigh", "thoughts": "t4", "id": "int_h2"},
        {"text": "neon", "thoughts": "t5", "id": "int_n1"},
        {"text": "neon xhigh", "thoughts": "t6", "id": "int_n2"},
        {"text": "helium", "thoughts": "t7", "id": "int_he1"},
        {"text": "helium minimal", "thoughts": "t8", "id": "int_he2"},
        {"text": "helium xhigh", "thoughts": "t9", "id": "int_he3"},
    ]

    for idx, (model_id, selected, expected) in enumerate([
        ("gemini-4-carbon", "None", "medium"),
        ("gemini-4-carbon-cyber-permissive", "None", "high"),
        ("gemini-4-hydrogen", "None", "high"),
        ("gemini-4-hydrogen", "xhigh", "xhigh"),
        ("gemini-4-neon", "None", "high"),
        ("gemini-4-neon", "xhigh", "xhigh"),
        ("gemini-helium", "None", "high"),
        ("gemini-helium", "minimal", "minimal"),
        ("gemini-helium", "xhigh", "xhigh"),
    ]):
        args = _execute_kwargs(
            model=model_id,
            thinking_level=selected,
            include_thoughts=True,
            max_output_tokens=131072,
            timeout=1200,
        )
        interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
        call = mock_interactions_client.calls[idx]
        assert call["model"] == model_id
        assert call["generation_config"]["thinking_level"] == expected
        assert call["generation_config"]["thinking_summaries"] == "auto"
        assert call["generation_config"]["max_output_tokens"] == 131072
        assert call["timeout"] == 1200.0


@pytest.mark.parametrize(
    ("model_id", "bad_level"),
    [
        ("gemini-4-carbon", "minimal"),
        ("gemini-4-carbon-cyber-permissive", "minimal"),
        ("gemini-4-hydrogen", "minimal"),
        ("gemini-4-neon", "minimal"),
        ("gemini-4-carbon", "xhigh"),
        ("gemini-4-carbon-cyber-permissive", "xhigh"),
        ("gemini-4-argon", "xhigh"),
        ("gemini-3.8-flash", "xhigh"),
        ("gemini-3.1-pro-preview", "xhigh"),
    ],
)
def test_interactions_gemini_4_rejects_invalid_thinking_levels(mock_interactions_client, model_id, bad_level):
    args = _execute_kwargs(model=model_id, thinking_level=bad_level)
    with pytest.raises(ValueError):
        interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert len(mock_interactions_client.calls) == 0


def _make_audio(duration_sec=0.1, sample_rate=16000, channels=2, batch=1, freq=440.0):
    n = int(round(duration_sec * sample_rate))
    t = torch.linspace(0.0, duration_sec, n, dtype=torch.float32)
    base = torch.sin(2.0 * torch.pi * freq * t)
    per_channel = torch.stack([base * (0.5 / (c + 1)) for c in range(channels)], dim=0)
    waveform = torch.stack([per_channel + 0.05 * b for b in range(batch)], dim=0)
    return {"waveform": waveform, "sample_rate": sample_rate}


def test_interactions_schema_places_audio_before_response_schema_and_image_autogrow_last():
    schema = interactions_nodes.SSL_GeminiInteractionsTextPrompt.define_schema()
    assert schema.inputs[-5].id == "engine"
    assert schema.inputs[-4].id == "video"
    assert schema.inputs[-3].id == "audio"
    assert schema.inputs[-3].optional is True
    assert schema.inputs[-2].id == "response_schema"
    assert schema.inputs[-1].id == "image_inputs"


def test_interactions_multimodal_audio_ordering_and_validation(mock_interactions_client):
    mock_interactions_client.responses = [{"text": "Heard audio", "id": "int_aud_1"}]
    audio_cfg = interactions_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_timestamp=True,
        audio_inputs={"audio_1": _make_audio(batch=2)},
    )[0]
    fake_img = torch.zeros((1, 8, 8, 3), dtype=torch.float32)

    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(
        **_execute_kwargs(
            image_inputs={"image_1": fake_img},
            video={"video": FakeVideo(b"fake video"), "fps": 12},
            audio=audio_cfg,
            prompt="Describe all media",
        )
    )

    assert output[0] == "Heard audio"
    items = mock_interactions_client.calls[0]["input"]
    assert [item["type"] for item in items] == ["image", "video", "audio", "audio", "text"]
    assert items[1]["processing"] == {"type": "static", "fps": 12.0}
    assert items[2]["mime_type"] == "audio/mp3"
    assert items[3]["mime_type"] == "audio/mp3"

    from google.genai._gaos.types.interactions.audiocontent import AudioContent
    from google.genai._gaos.types.interactions.videocontent import VideoContent
    validated_video = VideoContent(**items[1])
    assert validated_video.processing.fps == 12.0
    validated_audio = AudioContent(**items[2])
    assert base64.b64decode(validated_audio.data) == items[2]["data"].getvalue()


def test_interactions_audio_fingerprint_and_image_model_forwarding(mock_interactions_client, monkeypatch):
    mock_interactions_client.responses = [
        {"text": "resp-a", "id": "int_a"},
        {"text": "resp-b", "id": "int_b"},
    ]
    audio_a = interactions_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_inputs={"audio_1": _make_audio(freq=440.0)},
    )[0]
    audio_b = interactions_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_inputs={"audio_1": _make_audio(freq=880.0)},
    )[0]

    args = _execute_kwargs(use_seed=True, seed=5, audio=audio_a)
    first = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    second = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    args["audio"] = audio_b
    third = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert first[0] == second[0] == "resp-a"
    assert third[0] == "resp-b"
    assert len(mock_interactions_client.calls) == 2

    forwarded = []

    def fake_generate(**kwargs):
        forwarded.append(kwargs)
        return interactions_nodes.IO.NodeOutput("img", torch.zeros((1, 8, 8, 3)), 0, "", "")

    monkeypatch.setattr(interactions_nodes.SSL_GeminiTextPrompt, "execute", fake_generate)
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(
        **_execute_kwargs(model="gemini-3.1-flash-image", include_images=True, audio=audio_a)
    )
    assert forwarded[0]["audio"] == audio_a


def test_interactions_engine_generate_content_rerouting(mock_interactions_client, monkeypatch):
    forwarded = []
    fake_img = torch.zeros((1, 8, 8, 3), dtype=torch.float32)

    def fake_generate(**kwargs):
        forwarded.append(kwargs)
        p = kwargs.get("prompt")
        if isinstance(p, list):
            return interactions_nodes.IO.NodeOutput(
                [f"resp: {x}" for x in p],
                [fake_img] * len(p),
                [123] * len(p),
                ["{}"] * len(p),
                ["thought"] * len(p),
            )
        return interactions_nodes.IO.NodeOutput("single resp", fake_img, 123, "{}", "thought")

    monkeypatch.setattr(interactions_nodes.SSL_GeminiTextPrompt, "execute", fake_generate)

    # 1. Single execution with engine="generate_content"
    args_single = _execute_kwargs(
        prompt="caption me",
        model="gemini-2.5-flash",
        engine="generate_content",
    )
    output_single = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_single)

    assert output_single[0] == "single resp"
    assert output_single[5] == ""  # interaction_id is empty string for GenerateContent
    assert len(forwarded) == 1
    assert forwarded[0]["prompt"] == "caption me"
    assert forwarded[0]["model"] == "gemini-2.5-flash"
    assert len(mock_interactions_client.calls) == 0  # interactions client bypassed

    # 2. Batch execution with engine="generate_content"
    args_batch = _execute_kwargs(
        prompt=["cap1", "cap2", "cap3"],
        model="gemini-2.5-flash",
        engine="generate_content",
    )
    output_batch = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_batch)

    assert isinstance(output_batch[0], list)
    assert output_batch[0] == ["resp: cap1", "resp: cap2", "resp: cap3"]
    assert output_batch[5] == ["", "", ""]  # interaction_id list aligned with batch
    assert len(forwarded) == 2
    assert len(mock_interactions_client.calls) == 0

    # 3. Vertex v1beta api_version adapted to v1beta1 for GenerateContent
    vertex_cfg = _config(use_vertexai_env=True, api_version="v1beta")
    args_vertex = _execute_kwargs(
        config=vertex_cfg,
        prompt="vertex caption",
        model="gemini-2.5-flash",
        engine="generate_content",
    )
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_vertex)
    assert forwarded[2]["config"]["api_version"] == "v1beta1"

    # 4. media_resolution="ultra_high" is clamped to "high" and Interactions-only kwargs are stripped
    args_ultra = _execute_kwargs(
        prompt="ultra res caption",
        model="gemini-helium",
        engine="generate_content",
        media_resolution="ultra_high",
        store="disabled",
    )
    interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_ultra)
    assert forwarded[3]["media_resolution"] == "high"
    assert forwarded[3]["chain_list_turns"] is False
    for stripped_key in ("store", "previous_interaction_id", "engine", "response_format"):
        assert stripped_key not in forwarded[3]

    # 5. Image generation model gemini-nano-banana-3 routes to GenerateContent even when engine="interactions"
    args_nb3 = _execute_kwargs(
        prompt="draw a banana",
        model="gemini-nano-banana-3",
        engine="interactions",
        image_size="8K",
    )
    output_nb3 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_nb3)
    assert output_nb3[0] == "single resp"
    assert output_nb3[5] == ""
    assert len(forwarded) == 5
    assert forwarded[4]["model"] == "gemini-nano-banana-3"
    assert forwarded[4]["image_size"] == "8K"
    assert len(mock_interactions_client.calls) == 0


def test_interactions_audio_list_input_batches_turns_one_clip_per_turn(mock_interactions_client):
    mock_interactions_client.responses = [
        {"text": "Turn 1", "id": "int_a1"},
        {"text": "Turn 2", "id": "int_a2"},
        {"text": "Turn 3", "id": "int_a3"},
        {"text": "Turn 4", "id": "int_a4"},
    ]
    interactions_nodes.SSL_GeminiInteractionsTextPrompt._cache.clear()

    clips = [
        _make_audio(freq=220.0),
        _make_audio(freq=330.0),
        _make_audio(freq=440.0),
        _make_audio(freq=550.0),
    ]
    audio_cfg = interactions_nodes.SSL_GeminiAudioConfig.execute(
        format="mp3",
        audio_inputs={"audio_1": clips},
    )[0]

    args = _execute_kwargs(audio=audio_cfg)
    output = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)

    assert isinstance(output[0], list) and len(output[0]) == 4
    assert output[0] == ["Turn 1", "Turn 2", "Turn 3", "Turn 4"]
    assert len(mock_interactions_client.calls) == 4

    for call in mock_interactions_client.calls:
        items = call["input"]
        audio_items = [it for it in items if it.get("type") == "audio"]
        assert len(audio_items) == 1


def test_custom_store_mode_and_list_chaining(mock_interactions_client):
    interactions_nodes.GeminiInteractionsStoreManager.clear()
    interactions_nodes.SSL_GeminiInteractionsTextPrompt._cache.clear()

    # Step 1: First call with named custom session "story_alpha" (not yet in store)
    mock_interactions_client.responses = [
        {"text": "Part 1", "id": "srv_id_101"},
    ]
    args1 = _execute_kwargs(
        prompt="Tell story part 1",
        store="custom",
        previous_interaction_id="story_alpha",
    )
    out1 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args1)
    assert out1[0] == "Part 1"
    assert out1[5] == "srv_id_101"
    # Call 1 should NOT have previous_interaction_id passed to client because alias was new
    assert "previous_interaction_id" not in mock_interactions_client.calls[0]
    # Alias should now be bound in store
    assert interactions_nodes.GeminiInteractionsStoreManager.get_named_interaction_id("story_alpha") == "srv_id_101"

    # Step 2: Second single call with same alias "story_alpha"
    mock_interactions_client.responses = [
        {"text": "Part 2", "id": "srv_id_102"},
    ]
    args2 = _execute_kwargs(
        prompt="Tell story part 2",
        store="custom",
        previous_interaction_id="story_alpha",
    )
    out2 = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args2)
    assert out2[0] == "Part 2"
    assert out2[5] == "srv_id_102"
    # Call 2 MUST continue from srv_id_101
    assert mock_interactions_client.calls[1].get("previous_interaction_id") == "srv_id_101"
    # Alias updated to latest
    assert interactions_nodes.GeminiInteractionsStoreManager.get_named_interaction_id("story_alpha") == "srv_id_102"

    # Step 3: Batch list execution with store="custom" and fresh alias "batch_session"
    mock_interactions_client.responses = [
        {"text": "Batch turn 0", "id": "batch_id_0"},
        {"text": "Batch turn 1", "id": "batch_id_1"},
        {"text": "Batch turn 2", "id": "batch_id_2"},
    ]
    args_batch = _execute_kwargs(
        prompt=["prompt A", "prompt B", "prompt C"],
        store="custom",
        previous_interaction_id="batch_session",
    )
    out_batch = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args_batch)
    assert out_batch[0] == ["Batch turn 0", "Batch turn 1", "Batch turn 2"]
    assert out_batch[5] == ["batch_id_0", "batch_id_1", "batch_id_2"]
    # Turn 0 had no prev ID
    assert "previous_interaction_id" not in mock_interactions_client.calls[2]
    # Turn 1 chained on batch_id_0
    assert mock_interactions_client.calls[3].get("previous_interaction_id") == "batch_id_0"
    # Turn 2 chained on batch_id_1
    assert mock_interactions_client.calls[4].get("previous_interaction_id") == "batch_id_1"
    # Final alias in store points to batch_id_2
    assert interactions_nodes.GeminiInteractionsStoreManager.get_named_interaction_id("batch_session") == "batch_id_2"


def test_custom_store_mode_expired_alias_eviction(mock_interactions_client):
    interactions_nodes.GeminiInteractionsStoreManager.clear()
    interactions_nodes.SSL_GeminiInteractionsTextPrompt._cache.clear()

    # Pre-seed alias with an expired server ID
    interactions_nodes.GeminiInteractionsStoreManager.set_named_interaction_id(
        "expired_alias", "stale_server_id", "gemini-2.5-flash"
    )

    # First call with stale ID fails 404, fallback starts fresh turn
    mock_interactions_client.responses = [
        RuntimeError("404: Interaction not found or expired"),
        {"text": "Recovered fresh text", "id": "new_healthy_server_id"},
    ]
    args = _execute_kwargs(
        prompt="Tell me something after expire",
        store="custom",
        previous_interaction_id="expired_alias",
    )
    out = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)
    assert out[0] == "Recovered fresh text"
    assert out[5] == "new_healthy_server_id"

    # Verify stale ID was evicted and replaced by healthy ID
    assert interactions_nodes.GeminiInteractionsStoreManager.get_named_interaction_id("expired_alias") == "new_healthy_server_id"


def test_custom_store_settled_fingerprint_cache_and_batch_head(mock_interactions_client):
    interactions_nodes.SSL_GeminiInteractionsStore.execute(clear_history=True)
    mock_interactions_client.responses = [
        {"text": "R1", "id": "srv_1"},
        {"text": "R2", "id": "srv_2"},
        {"text": "R3", "id": "srv_3"},
        {"text": "B0", "id": "b_0"},
        {"text": "B1", "id": "b_1"},
    ]
    args = _execute_kwargs(
        config=[_config(use_cache=True, cache_seed=77)],
        prompt=["Turn 1"],
        store=["custom"],
        previous_interaction_id=["alpha_id"],
        use_seed=[True],
        seed=[42],
    )
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)[5] == ["srv_1"]
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)[5] == ["srv_1"]
    assert len(mock_interactions_client.calls) == 1

    args["prompt"] = ["Turn 2"]
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)[5] == ["srv_2"]
    assert mock_interactions_client.calls[-1]["previous_interaction_id"] == "srv_1"
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)[5] == ["srv_2"]
    assert len(mock_interactions_client.calls) == 2

    interactions_nodes.SSL_GeminiInteractionsStore.execute(clear_history=True)
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**args)[5] == ["srv_3"]
    assert "previous_interaction_id" not in mock_interactions_client.calls[-1]

    batch = _execute_kwargs(
        config=[_config(use_cache=True, cache_seed=77)],
        prompt=["B0", "B1"],
        store=["custom"],
        previous_interaction_id=["batch_id"],
        use_seed=[True],
        seed=[10],
    )
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**batch)[5] == ["b_0", "b_1"]
    assert len(mock_interactions_client.calls) == 5
    assert interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(**batch)[5] == ["b_0", "b_1"]
    assert len(mock_interactions_client.calls) == 5


def test_interactions_generate_content_route_gemini_3_models(monkeypatch, tmp_path):
    from custom_nodes.ComfyUI_Gemini_Expanded_API import gemini_nodes

    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = SimpleNamespace(
                generate_content=lambda **kw: (
                    calls.append(kw["config"].model_copy(deep=True)),
                    SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text="ok", thought=False, inline_data=None)]))]),
                )[1]
            )

    monkeypatch.setattr(gemini_nodes.genai, "Client", FakeClient)
    monkeypatch.setattr(gemini_nodes.folder_paths, "get_output_directory", lambda: str(tmp_path))
    gemini_nodes.SSL_GeminiTextPrompt._cache.clear()
    gemini_nodes.SSL_GeminiTextPrompt._client_cache.clear()

    for model in ("gemini-3.1-flash-lite", "gemini-3.5-flash"):
        out = interactions_nodes.SSL_GeminiInteractionsTextPrompt.execute(
            **_execute_kwargs(
                config=[_config()],
                prompt=["test prompt"],
                model=[model],
                engine=["generate_content"],
                thinking_level=["low"],
                thinking_budget=[0],
                temperature=[0.8],
            )
        )
        assert out[0] == ["ok"]
        assert calls[-1].thinking_config.thinking_level.value == "LOW"
        assert calls[-1].thinking_config.thinking_budget is None
        assert calls[-1].temperature == 0.8
    assert len(calls) == 2


