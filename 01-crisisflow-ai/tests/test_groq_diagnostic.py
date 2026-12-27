import json
import sqlite3
from contextlib import closing

import httpx
import pytest
from pydantic import ValidationError

from scripts.diagnose_groq import Minimal, minimal_request
from shared.providers.base import ProviderError
from shared.fixtures import FixtureProvider, samples
from shared.pipeline import analyze
from shared.schemas import Extraction
from test_provider import local_directory, provider


def test_minimal_request(local_directory):
    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-20b"
        assert body["max_completion_tokens"] == 1600
        fmt = body["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        assert set(schema["required"]) == set(schema["properties"]) == {
            "disaster_type", "affected_people_count"
        }
        assert not schema["additionalProperties"]
        assert schema["properties"]["affected_people_count"]["anyOf"] == [
            {"type": "integer"}, {"type": "null"}
        ]
        assert json.loads(body["messages"][1]["content"])["untrusted_report"].startswith("Flood at Pine Bend")
        return httpx.Response(200, json={
            "model": body["model"], "choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"disaster_type":"flood","affected_people_count":12}'
            }}]
        })

    adapter = provider(local_directory, handler, budget=1)
    assert adapter.client.max_retries == 0
    minimal_request(adapter)


def test_minimal_rejection_counted_and_sanitized(local_directory):
    def handler(request):
        return httpx.Response(400, json={"error": {
            "code": "json_validate_failed", "message": "private offline-test"
        }})

    adapter = provider(local_directory, handler, budget=1)
    with pytest.raises(ProviderError, match="invalid_request") as failure:
        minimal_request(adapter)
    assert "offline-test" not in str(failure.value)
    assert failure.value.__notes__ == ["json_validate_failed"]
    with closing(sqlite3.connect(adapter.ledger)) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1


def test_minimal_count_validation():
    assert Minimal(disaster_type="unknown", affected_people_count=None).affected_people_count is None
    with pytest.raises(ValidationError):
        Minimal(disaster_type="flood", affected_people_count=-1)


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
def test_full_extraction_wire_and_validation(local_directory, model):
    report = samples()["flood-en"]["report"]
    fixture = analyze(report, FixtureProvider(), "offline").extraction
    original = Extraction.model_json_schema()

    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == model
        assert body["reasoning_effort"] == "low" and not body["include_reasoning"]
        assert body["max_completion_tokens"] == 3072
        fmt = body["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        assert "$defs" not in schema and "$ref" not in json.dumps(schema)
        assert set(schema["required"]) == set(original["required"])
        assert schema["properties"]["disaster_type"]["enum"] == original["$defs"]["Disaster"]["enum"]
        assert schema["properties"]["humanitarian_category"]["enum"] == original["$defs"]["Humanitarian"]["enum"]
        evidence = schema["properties"]["evidence"]["items"]
        assert not evidence["additionalProperties"] and set(evidence["required"]) == {"quote", "field"}
        assert schema["properties"]["affected_people_count"]["anyOf"] == [
            {"type": "integer"}, {"type": "null"}
        ]
        return httpx.Response(200, json={"model": model, "choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": fixture.model_dump_json()}}
        ]})

    adapter = provider(local_directory, handler, budget=1)
    result = analyze(report, adapter, model, settings=adapter.settings)
    assert result.extraction == fixture
    assert result.metadata.human_review_status == "pending"
    assert result.metadata.live_requests == 1
    assert Extraction.model_json_schema() == original


def test_full_rejection_has_safe_code_and_one_attempt(local_directory):
    def handler(request):
        return httpx.Response(400, json={"error": {
            "code": "json_validate_failed", "failed_generation": "offline-test"
        }})

    adapter = provider(local_directory, handler, budget=1)
    with pytest.raises(ProviderError, match="invalid_request") as failure:
        analyze(samples()["flood-en"]["report"], adapter, "openai/gpt-oss-20b",
                settings=adapter.settings)
    assert failure.value.__notes__ == ["json_validate_failed"]
    assert len(failure.value.attempts) == 1
    assert "offline-test" not in str(failure.value)
