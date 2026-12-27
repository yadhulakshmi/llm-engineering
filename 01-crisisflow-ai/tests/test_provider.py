import json
from pathlib import Path
from tempfile import TemporaryDirectory

import groq
import httpx
import pytest

from shared.config import ROOT, ConfigurationError, Settings
from shared.providers.base import ProviderError
from shared.providers.groq_provider import GroqProvider
from shared.schemas import Extraction


@pytest.fixture
def local_directory():
    with TemporaryDirectory(dir=ROOT) as directory:
        yield Path(directory)


def provider(local_directory, handler, budget=2, retries=0, approved=True):
    settings = Settings(GROQ_API_KEY="offline-test", MAX_LIVE_REQUESTS=budget, MAX_RETRIES=retries)
    client = groq.Groq(api_key="offline-test", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return GroqProvider(settings, approved=approved, client=client, ledger=local_directory / "test.db")


def generate(adapter):
    return adapter.generate("openai/gpt-oss-20b", [{"role": "user", "content": "test"}],
                            Extraction.model_json_schema())


def test_missing_credentials():
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        GroqProvider(Settings())


@pytest.mark.parametrize("budget,approved", [(0, True), (1, False)])
def test_live_gate(local_directory, budget, approved):
    adapter = provider(local_directory, lambda request: pytest.fail("Unexpected request"), budget, approved=approved)
    with pytest.raises(ConfigurationError):
        generate(adapter)


def test_sdk_format_and_usage(local_directory):
    def handler(request):
        payload = json.loads(request.content)
        assert request.url.path == "/openai/v1/chat/completions"
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        for obj in (schema, schema["$defs"]["Evidence"]):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])
        assert "incident_id" not in schema["properties"]
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": "actual",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "{}"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        })

    response = generate(provider(local_directory, handler))
    assert response.actual_model == "actual"
    assert (response.input_tokens, response.output_tokens, response.total_tokens) == (9, 2, 11)


@pytest.mark.parametrize("status,category", [(401, "authentication"), (404, "unsupported_model"),
                                             (429, "rate_limit"), (400, "invalid_request")])
def test_no_retry(local_directory, status, category):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": {"message": "private"}})

    with pytest.raises(ProviderError, match=category):
        generate(provider(local_directory, handler, retries=1))
    assert len(calls) == 1


def test_unsupported_model_code(local_directory):
    def handler(request):
        return httpx.Response(400, json={"error": {"code": "model_not_found"}})

    with pytest.raises(ProviderError, match="unsupported_model"):
        generate(provider(local_directory, handler))


def test_model_listing(local_directory):
    def handler(request):
        assert request.url.path == "/openai/v1/models"
        return httpx.Response(200, json={"data": [
            {"id": "openai/gpt-oss-20b"}, {"id": "unrelated"},
        ]})

    adapter = provider(local_directory, handler, budget=0)
    assert adapter.accessible_models() == ["openai/gpt-oss-20b"]
    assert not adapter.ledger.exists()


def test_timeout_budget_persists_across_instances(local_directory):
    calls = []

    def timeout(request):
        calls.append(1)
        raise httpx.ReadTimeout("offline")

    with pytest.raises(ProviderError, match="timeout"):
        generate(provider(local_directory, timeout, retries=1))
    with pytest.raises(ProviderError, match="budget_exhausted"):
        generate(provider(local_directory, timeout))
    assert len(calls) == 2


def test_retry_consumes_last_slot(local_directory):
    from shared.pipeline import analyze

    def timeout(request):
        raise httpx.ReadTimeout("offline")

    adapter = provider(local_directory, timeout, budget=1, retries=1)
    with pytest.raises(ProviderError, match="budget_exhausted") as failure:
        analyze("Flood", adapter, settings=adapter.settings)
    assert len(failure.value.attempts) == 1
    assert failure.value.attempts[0].error == "timeout"
