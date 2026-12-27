import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from scripts.verify_phase3 import held_out
from shared.batch import export_jsonl, process, read_records, summarize
from shared.config import ROOT, Settings
from shared.evaluation import evaluate
from shared.fixtures import FixtureProvider, samples
from shared.normalization import detect_language
from shared.pipeline import analyze
from shared.providers.base import Response
from shared.storage import Store
from test_provider import local_directory, provider


def test_held_out_disjoint_and_labelled():
    rows = list(held_out().values())
    assert len(rows) == 30 and len({r["report"] for r in rows}) == 29
    assert all(r["synthetic"] and r["split"] == "held_out" for r in rows)
    assert all(detect_language(r["report"]) == r["language"] for r in rows)
    assert not {r["report"] for r in rows} & {r["report"] for r in samples().values()}
    assert all("affected_people_count" in r["expected"] for r in rows)


@pytest.mark.parametrize("suffix", ["csv", "jsonl"])
def test_input_partial_failure_and_export(suffix):
    row = samples()["flood-ml"]
    with TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / ("input." + suffix)
        if suffix == "csv":
            text = 'id,report\na,"' + row["report"] + '"\nb,\nc,"' + row["report"] + '"\n'
        else:
            line = json.dumps(row, ensure_ascii=False)
            text = line + "\n{bad}\n" + line + "\n"
        path.write_text(text, encoding="utf-8")
        results = process(read_records(path), FixtureProvider(), store=Store(path.with_suffix(".db")))
        assert [item["status"] for item in results] == ["success", "failed", "success"]
        assert results[2]["metadata"]["cache"]["hit"] == "exact"
        assert results[0]["metadata"]["incident_id"] != results[2]["metadata"]["incident_id"]
        assert summarize(results)["live_requests"] == 0
        out = Path(directory) / "out.jsonl"
        export_jsonl(results, out)
        assert list(read_records(out)) == results
        assert "വെള്ളപ്പൊക്കം" in out.read_text(encoding="utf-8")


def test_invalid_batch_and_unsupported_inputs():
    with pytest.raises(ValueError, match="limit"):
        process([{}] * 6, FixtureProvider())
    rows = process([None, {}, {"report": 12}, {"report": "Unseen text"}], FixtureProvider())
    assert [r["error"] for r in rows] == ["invalid_record"] * 3 + ["unsupported_fixture"]
    assert not any("extraction" in r for r in rows)


def test_budget_stops_batch(local_directory):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"code": "json_validate_failed"}})

    adapter = provider(local_directory, handler, budget=1)
    rows = process([samples()["flood-en"]] * 3, adapter, settings=adapter.settings)
    assert len(calls) == 1
    assert [r["status"] for r in rows] == ["failed", "failed", "skipped"]
    assert rows[1]["error"] == "budget_exhausted"
    assert summarize(rows)["live_requests"] == 1


def labelled():
    rows = [samples()[name] for name in ("flood-en", "negation")]
    for row in rows:
        row["language"] = "english"
        row["tags"] = [row["id"]]
    return rows


def test_metrics_and_missing_negation():
    labels = labelled()
    rows = process(labels, FixtureProvider())
    metrics = evaluate(labels, rows)
    assert metrics["missing_values"]["correct"] == 1
    assert metrics["negation"]["correct"] == 1
    assert metrics["injection"]["value"] is None
    assert metrics["disaster"]["macro_f1"] == 1
    rows[1]["extraction"]["disaster_type"] = "flood"
    rows[1]["extraction"]["affected_people_count"] = 0
    metrics = evaluate(labels, rows)
    assert metrics["disaster"]["accuracy"]["value"] == 0.5
    assert metrics["disaster"]["macro_precision"] == 0.25
    assert metrics["disaster"]["macro_recall"] == 0.5
    assert metrics["disaster"]["macro_f1"] == pytest.approx(1 / 3)
    assert metrics["negation"]["value"] == metrics["missing_values"]["value"] == 0


def test_mixed_sources_rejected():
    labels = labelled()
    rows = process(labels, FixtureProvider())
    rows[0]["source"] = "groq"
    with pytest.raises(ValueError, match="separately"):
        evaluate(labels, rows)


def test_json_and_schema_rates():
    labels = labelled()

    class BadProvider:
        source = "mock"
        replies = iter(["{", "{}"])

        def generate(self, *args):
            return Response(next(self.replies))

    rows = process(labels, BadProvider(), settings=Settings(MAX_REPAIRS=0),
                   model="openai/gpt-oss-20b")
    metrics = evaluate(labels, rows)
    assert metrics["json_validity"]["value"] == 0.5
    assert metrics["schema_validity"]["value"] == 0
    assert metrics["evidence_without_warnings"]["value"] is None


def test_temporal_recency_is_not_urgency():
    report = samples()["flood-en"]["report"]
    data = analyze(report, FixtureProvider()).extraction.model_dump(mode="json")
    data["reported_urgency_indicators"] = ["this morning"]
    data["evidence"].append({"field": "reported_urgency_indicators", "quote": "this morning"})

    class TemporalProvider:
        source = "mock"

        def generate(self, *args):
            return Response(json.dumps(data))

    result = analyze(report, TemporalProvider())
    assert result.extraction.reported_datetime == "this morning"
    assert result.extraction.reported_urgency_indicators == []
    assert result.metadata.processing_status == "needs_review"
    assert result.metadata.human_review_status == "pending"
    explicit = analyze(samples()["wildfire"]["report"], FixtureProvider())
    assert explicit.extraction.reported_urgency_indicators == ["urgently"]
