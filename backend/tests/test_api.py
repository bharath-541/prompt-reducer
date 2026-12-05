import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.compression import MODEL_NAME, CompressionService


class FakeTokenizer:
    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_string(self, tokens):
        return " ".join(tokens)


class FakeCompressor:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.tokenizer = FakeTokenizer()
        self.max_seq_len = 512
        self.inference_lengths = []
        self.device = "cpu"

    def get_token_length(self, text, **kwargs):
        return len(text.split())

    def compress_prompt_llmlingua2(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        self.inference_lengths.append(self.max_seq_len)
        if self.fail:
            raise RuntimeError("inference failed")
        return {"compressed_prompt": "Project deadline Friday."}


@pytest.fixture
def api():
    compressor = FakeCompressor()
    service = CompressionService(loader=lambda: compressor)
    service.load()
    # No lifespan here: the service is preloaded with a test double.
    return TestClient(create_app(service)), service, compressor


def test_default_rate_and_actual_statistics(api):
    client, _, compressor = api
    prompt = "Please remember that the project deadline is Friday."
    response = client.post("/compress", json={"prompt": prompt})
    assert response.status_code == 200
    result = response.json()
    assert result["compressed_prompt"] == "Project deadline Friday."
    assert result["compression_rate"] == 0.5
    assert result["origin_tokens"] == 8
    assert result["compressed_tokens"] == 3
    assert result["actual_rate"] == 0.375
    assert result["reduction_percent"] == 62.5
    assert compressor.calls[0][0] == prompt
    assert compressor.calls[0][1]["rate"] == 0.5


def test_configured_rate_reaches_model(api):
    client, _, compressor = api
    response = client.post("/compress", json={"prompt": "A long enough prompt.", "compression_rate": 0.25})
    assert response.status_code == 200
    assert compressor.calls[0][1]["rate"] == 0.25


def test_short_prompt_avoids_512_position_padding(api):
    client, _, compressor = api
    assert client.post("/compress", json={"prompt": "A short prompt."}).status_code == 200
    assert compressor.inference_lengths == [32]
    assert compressor.max_seq_len == 512


@pytest.mark.parametrize("word_count, expected_length", [(30, 32), (31, 64), (510, 512), (600, 512)])
def test_padding_covers_special_tokens_and_keeps_long_prompt_chunking(api, word_count, expected_length):
    client, _, compressor = api
    assert client.post("/compress", json={"prompt": "word " * word_count}).status_code == 200
    assert compressor.inference_lengths == [expected_length]
    assert compressor.max_seq_len == 512


def test_full_length_preserves_exact_text_without_inference(api):
    client, _, compressor = api
    prompt = "  Exact CASE 👋\n\tindentation and punctuation!?  "
    result = client.post("/compress", json={"prompt": prompt, "compression_rate": 1.0}).json()
    assert result["compressed_prompt"] == prompt
    assert result["actual_rate"] == 1
    assert result["reduction_percent"] == 0
    assert compressor.calls == []


@pytest.mark.parametrize("payload", [
    {"prompt": ""},
    {"prompt": " \n\t "},
    {"prompt": 123},
    {"prompt": "x" * 20001},
    {"prompt": "hello", "compression_rate": 0},
    {"prompt": "hello", "compression_rate": 1.01},
    {"prompt": "hello", "compression_rate": True},
    {"prompt": "hello", "compression_rate": "0.5"},
    {"prompt": "hello", "unexpected": "value"},
])
def test_invalid_inputs_are_rejected(api, payload):
    client, _, compressor = api
    assert client.post("/compress", json=payload).status_code == 422
    assert compressor.calls == []


def test_model_loading_and_failure_are_actionable(api):
    client, service, _ = api
    service.status = "loading"
    assert client.get("/health").json()["status"] == "loading"
    response = client.post("/compress", json={"prompt": "A valid prompt."})
    assert response.status_code == 503
    assert "loading" in response.json()["detail"]
    service.status = "error"
    response = client.post("/compress", json={"prompt": "A valid prompt."})
    assert response.status_code == 503
    assert "backend terminal" in response.json()["detail"]


def test_busy_model_does_not_queue_unbounded_inference(api):
    client, service, _ = api
    with service._inference_lock:
        response = client.post("/compress", json={"prompt": "A valid prompt."})
    assert response.status_code == 429
    assert client.post("/compress", json={"prompt": "Retry after first request."}).status_code == 200


def test_inference_failure_releases_lock_and_hides_internal_error(api):
    client, _, compressor = api
    compressor.fail = True
    response = client.post("/compress", json={"prompt": "A valid prompt."})
    assert response.status_code == 500
    assert "inference failed" not in response.text
    assert compressor.max_seq_len == 512
    compressor.fail = False
    assert client.post("/compress", json={"prompt": "Retry after failed inference."}).status_code == 200


def test_token_limit_is_not_silently_truncated(api):
    client, _, compressor = api
    response = client.post("/compress", json={"prompt": "x " * 4097})
    assert response.status_code == 422
    assert "4096-token" in response.json()["detail"]
    assert compressor.calls == []


def test_model_load_failure_is_reported():
    def broken_loader():
        raise OSError("Missing weights")
    service = CompressionService(loader=broken_loader)
    service.load()
    assert service.status == "error"


def test_cors_accepts_extension_and_local_preview_only(api):
    client, _, _ = api
    for origin in ["chrome-extension://" + "a" * 32, "http://127.0.0.1:8765"]:
        response = client.options("/compress", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
    response = client.get("/health", headers={"Origin": "https://unrelated.example"})
    assert "access-control-allow-origin" not in response.headers


def test_health_identifies_model(api):
    result = api[0].get("/health").json()
    assert result["status"] == "ready"
    assert result["model"] == MODEL_NAME
    assert result["device"] == "cpu"
