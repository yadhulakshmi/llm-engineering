import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from shared.fixtures import FixtureProvider, samples
from shared.normalization import normalize
from shared.pipeline import analyze
from shared.providers.base import ProviderError, Response
from shared.schemas import Extraction


def fixture(name="flood-en"):
    return analyze(samples()[name]["report"], FixtureProvider(), "offline")


def mock(content):
    return SimpleNamespace(source="mock", generate=lambda *args: Response(
        content, "actual", 11, 7, 18, 1
    ))


@pytest.mark.parametrize("name", samples())
def test_synthetic_extraction(name):
    row = samples()[name]
    result = fixture(name)
    assert row["synthetic"]
    assert result.metadata.source == "synthetic_fixture"
    assert result.metadata.validation_warnings == []
    assert result.metadata.human_review_status == "pending"
    assert result.metadata.actual_model is None
    assert result.metadata.total_tokens is None
    fields = result.extraction.model_dump(mode="json")
    for key, value in row["expected"].items():
        assert fields[key] == value
    for evidence in fields["evidence"]:
        assert evidence["quote"] in row["report"]


@pytest.mark.parametrize("name,language", [
    ("flood-en", "english"), ("flood-ml", "malayalam"), ("mixed", "mixed"),
])
def test_language(name, language):
    assert fixture(name).metadata.detected_language == language


def test_metadata():
    first = fixture()
    result = analyze(samples()["flood-en"]["report"], mock(first.extraction.model_dump_json()), "requested")
    meta = result.metadata
    assert meta.incident_id != first.metadata.incident_id
    assert meta.requested_model == "requested" and meta.actual_model == "actual"
    assert (meta.input_tokens, meta.output_tokens, meta.total_tokens) == (11, 7, 18)
    assert meta.latency_ms >= 0 and meta.retry_count == 1


@pytest.mark.parametrize("bad", ["", " \n ", "x" * 4001])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        analyze(bad, FixtureProvider(), "offline")


def test_unicode():
    assert normalize("  Cafe\u0301 വെള്ളം ") == "Café വെള്ളം"


def test_injection_isolation():
    captured = []
    report = samples()["injection"]["report"]
    provider = mock(fixture("injection").extraction.model_dump_json())
    provider.generate = lambda model, messages, schema: captured.extend(messages) or Response(
        fixture("injection").extraction.model_dump_json()
    )
    result = analyze(report, provider, "offline")
    assert [item["role"] for item in captured] == ["system", "user"]
    assert report not in captured[0]["content"]
    assert json.loads(captured[1]["content"])["untrusted_report"] == report
    assert result.metadata.human_review_status == "pending"


@pytest.mark.parametrize("field,value", [
    ("affected_people_count", -1), ("affected_people_count", "12"),
    ("human_review_status", "verified"), ("incident_id", "invented"),
])
def test_invalid_fields(field, value):
    data = fixture().extraction.model_dump(mode="json")
    data[field] = value
    with pytest.raises(ValidationError):
        Extraction.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("body,category", [("{", "invalid_json"), ("{}", "invalid_schema")])
def test_bad_output(body, category):
    with pytest.raises(ProviderError, match=category):
        analyze("Flood", mock(body), "offline")


@pytest.mark.parametrize("issue", ["absent", "invented", "wrong_count"])
def test_unsupported_evidence(issue):
    data = fixture().extraction.model_dump(mode="json")
    if issue == "absent":
        data["evidence"] = []
    elif issue == "invented":
        data["evidence"][0]["quote"] = "fabricated"
    else:
        data["affected_people_count"] = 42
    result = analyze(samples()["flood-en"]["report"], mock(json.dumps(data)), "offline")
    assert result.metadata.processing_status == "needs_review"
    assert result.metadata.validation_warnings
    assert result.extraction.uncertainties
    if issue == "invented":
        assert result.extraction.disaster_type == "unknown"
    else:
        assert result.extraction.affected_people_count is None
