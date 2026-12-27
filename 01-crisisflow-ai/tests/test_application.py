import json
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from application import workspace
from shared.batch import read_upload
from shared.config import ROOT, ConfigurationError, Settings
from shared.fixtures import samples
from shared.providers.base import ProviderError
from shared.storage import Store
from test_provider import local_directory


@pytest.fixture
def app(monkeypatch, local_directory):
    monkeypatch.setattr(workspace, "DATABASE", local_directory / "incidents.db")
    monkeypatch.setattr(workspace, "attempts_used", lambda: 6)
    monkeypatch.setattr(Settings, "load", lambda: Settings())
    monkeypatch.setattr(workspace, "GroqProvider", OfflineGuard)
    test = AppTest.from_file(str(ROOT / "application/app.py"), default_timeout=30).run()
    assert not test.exception
    return test


class OfflineGuard:
    strict_models = {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"}

    def __init__(self, *args, **kwargs):
        pytest.fail("Unexpected live provider initialization")


def go(app, page):
    app.radio(key="page").set_value(page).run()
    assert not app.exception
    assert app.title[0].value == page


def test_startup_and_navigation(app):
    assert app.title[0].value == "Overview"
    for page in ("Incident Analysis", "Batch Processing", "Incident Registry", "LLM Evaluation", "AI Monitoring"):
        go(app, page)
    assert app.metric[0].value == "6"
    assert app.metric[3].value == "0"


def test_analysis_rerun_and_unsupported_input(app):
    go(app, "Incident Analysis")
    app.checkbox(key="use_e5").uncheck().run()
    app.button[0].click().run()
    assert not app.exception and app.metric[1].value == "12"
    app.run()
    assert len(Store(workspace.DATABASE).records()) == 1
    app.text_area[0].set_value("Unsupported synthetic example").run()
    app.button[0].click().run()
    assert app.error and len(Store(workspace.DATABASE).records()) == 1
    app.radio(key="mode").set_value("Live Groq").run()
    assert app.button[0].disabled
    app.checkbox(key="confirm_6").check().run()
    assert app.button[0].disabled
    app.selectbox(key="ceiling_6").set_value(7).run()
    assert app.button[0].disabled
    app.text_area[0].set_value(samples()["flood-en"]["report"]).run()
    assert not app.button[0].disabled
    app.run()
    assert len(Store(workspace.DATABASE).records()) == 1
    app.selectbox(key="example").set_value("flood-ml").run()
    assert app.button[0].disabled


def test_batch_workflow(app):
    go(app, "Batch Processing")
    app.checkbox(key="batch_e5").uncheck().run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "4"
    assert app.metric[2].value == "1"
    app.run()
    assert len(Store(workspace.DATABASE).records()) == 4


def test_review_workflow(app):
    store = Store(workspace.DATABASE)
    row = samples()["flood-en"]
    workspace.analyze_incident(row["report"], None, Settings(), store)
    go(app, "Incident Registry")
    app.selectbox[3].set_value("reviewed")
    app.text_area[0].set_value("Checked quotation")
    app.button[0].click().run()
    assert not app.exception
    record = store.records()[0]
    assert record["review"] == "reviewed" and record["notes"] == "Checked quotation"
    new = workspace.analyze_incident(row["report"], None, Settings(), store)
    assert new.metadata.cache.hit == "exact" and store.records()[0]["review"] == "pending"


@pytest.mark.parametrize("name,content", [
    ("file.csv", b"text\nhello"), ("file.txt", b"abc"), ("file.jsonl", b""),
    ("file.jsonl", b"{}\n{}\n"), ("file.csv", b"\xff"),
])
def test_invalid_upload(name, content):
    with pytest.raises(ValueError):
        read_upload(name, content, 1)


def test_upload_unicode():
    report = samples()["flood-ml"]["report"]
    content = json.dumps({"report": report}, ensure_ascii=False).encode()
    assert read_upload("input.jsonl", content, 1)[0]["report"] == report


def test_budget_and_live_lock(monkeypatch, local_directory):
    monkeypatch.setattr(workspace, "GroqProvider", OfflineGuard)
    store = Store(local_directory / "store.db")
    ledger = local_directory / "ledger.db"
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE attempts(id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO attempts VALUES (?)", [(i,) for i in range(6)])
    db.close()
    settings = Settings(MAX_LIVE_REQUESTS=7)
    assert workspace.budget(settings, 6)["available"] == 1
    assert workspace.budget(settings, 7)["available"] == 0
    assert workspace.budget(Settings(), 6)["available"] == 0
    for name, confirmed in [("flood-en", False), ("flood-ml", True)]:
        with pytest.raises(ConfigurationError):
            workspace.analyze_incident(samples()[name]["report"], None, settings, store,
                                       live=True, confirmed=confirmed, ledger=ledger)
    assert workspace.attempts_used(ledger) == 6


def test_provider_failure_is_safe():
    error = ProviderError("invalid_request")
    error.add_note("json_validate_failed")
    assert "No extraction" in workspace.failure_message(error)
    assert "private" not in workspace.failure_message(ProviderError("private"))


def test_fixture_metrics_are_separate():
    result = workspace.regression()
    assert result["source"] == "synthetic_fixture"
    assert result["batch"]["live_requests"] == 0 and result["batch"]["total_tokens"] is None
