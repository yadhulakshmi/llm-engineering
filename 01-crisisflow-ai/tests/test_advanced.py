import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from shared.config import ROOT, ConfigurationError, Settings
from shared.fixtures import FixtureProvider, samples
from shared.pipeline import analyze
from shared.providers.base import ProviderError, Response
from shared.providers.groq_provider import GroqProvider
from shared.routing import route
from shared.storage import Store, rejection

REPORT = samples()["flood-en"]["report"]
SETTINGS = Settings()


@pytest.fixture
def store():
    with TemporaryDirectory(dir=ROOT) as path:
        yield Store(Path(path) / "isolated.db")


class FakeEmbedding:
    identity = "test-only:1"

    def embed(self, report):
        return np.array([1, 0], dtype=np.float32)


class Scripted:
    source = "mock"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, model, messages, schema):
        self.calls.append((model, messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def valid():
    return Response(analyze(REPORT, FixtureProvider(), "offline").extraction.model_dump_json())


@pytest.mark.parametrize("text,language,reason", [
    ("Flood", "english", "routine"),
    ("Flood but unclear", "english", "ambiguous"),
    ("Flood and storm", "english", "multiple"),
    ("x" * 801, "english", "length"),
    ("വെള്ളം", "malayalam", "malayalam"),
    ("Flood വെള്ളം", "mixed", "mixed"),
])
def test_routes(text, language, reason):
    choice = route(text, language, SETTINGS)
    assert reason in choice.reason
    assert choice.model == (SETTINGS.GROQ_PRIMARY_MODEL if reason == "routine"
                            else SETTINGS.GROQ_FALLBACK_MODEL)


def test_manual_capability():
    model = SETTINGS.GROQ_FALLBACK_MODEL
    assert route(REPORT, "english", SETTINGS, model).model == model
    with pytest.raises(ConfigurationError):
        route(REPORT, "english", SETTINGS, model, {SETTINGS.GROQ_PRIMARY_MODEL})


def test_repair_then_fallback():
    provider = Scripted(Response("malformed"), Response("{}"), valid())
    result = analyze(REPORT, provider)
    assert [a.action for a in result.metadata.attempts] == ["initial", "repair", "fallback"]
    assert result.metadata.fallback_used and result.metadata.repair_attempts == 1
    assert provider.calls[-1][0] == SETTINGS.GROQ_FALLBACK_MODEL
    assert "malformed" not in str(provider.calls[1])
    assert result.metadata.live_requests == 0


@pytest.mark.parametrize("category", ["authentication", "rate_limit", "budget_exhausted", "invalid_request"])
def test_stop(category):
    provider = Scripted(ProviderError(category))
    with pytest.raises(ProviderError, match=category):
        analyze(REPORT, provider)
    assert len(provider.calls) == 1


def test_transient_fallback():
    provider = Scripted(ProviderError("timeout"), valid())
    assert analyze(REPORT, provider).metadata.fallback_used


def test_concurrent_budget(store):
    ledger = store.path.parent / "budget.db"
    settings = Settings(GROQ_API_KEY="test", MAX_LIVE_REQUESTS=8)

    def reserve(_):
        provider = GroqProvider(settings, client=object(), approved=True, ledger=ledger)
        try:
            provider._reserve()
        except ProviderError as exc:
            assert str(exc) == "budget_exhausted"
            return False
        return True

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(reserve, range(18))) == 8
    assert not reserve(0)


def test_cache_and_persistence(store):
    def process(**kwargs):
        return analyze(REPORT, FixtureProvider(), store=Store(store.path), embedder=FakeEmbedding(),
                       **kwargs).metadata

    original, cached = process(), process()
    assert original.cache.hit == "miss" and cached.cache.hit == "exact"
    assert cached.cache.source_id == original.incident_id
    assert cached.incident_id != original.incident_id and cached.human_review_status == "pending"
    assert cached.duplicate_count == 1 and cached.duplicates[0].review_required
    assert not cached.attempts and cached.total_tokens is None
    assert process(bypass_cache=True).cache.hit == "bypass"
    assert process(settings=Settings(GROQ_PRIMARY_MODEL="different")).cache.hit == "miss"
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT count(*) FROM incidents").fetchone()[0] == 4


@pytest.mark.parametrize("version", ["VERSION", "SCHEMA_VERSION"])
def test_invalidation(store, monkeypatch, version):
    analyze(REPORT, FixtureProvider(), store=store)
    monkeypatch.setattr("shared.pipeline." + version, "2.0")
    assert analyze(REPORT, FixtureProvider(), store=store).metadata.cache.hit == "miss"


def test_evidence_rechecked(store):
    analyze(REPORT, FixtureProvider(), store=store)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE incidents SET result=json_set(result, '$.extraction.evidence[0].quote', 'invented')")
    result = analyze(REPORT, FixtureProvider(), store=store)
    assert result.metadata.cache.hit == "miss" and result.metadata.attempts


def test_incompatible_model(store):
    embedder = FakeEmbedding()
    analyze(REPORT, FixtureProvider(), store=store, embedder=embedder)
    embedder.identity = "test-only:2"
    other = analyze(samples()["missing"]["report"], FixtureProvider(), store=store, embedder=embedder)
    assert other.metadata.cache.similarity is None and not other.metadata.duplicates


@pytest.mark.parametrize("changed,reason", [
    ("Cedar Hill", "reported_locations"), ("120", "affected_people_count"),
    ("not blocked", "negation"),
])
def test_semantic_guard(store, changed, reason):
    original = {"Cedar Hill": "Pine Bend", "120": "12", "not blocked": "blocked"}[changed]
    new = REPORT.replace(original, changed)
    analyze(REPORT, FixtureProvider(), store=store, embedder=FakeEmbedding())
    if reason == "negation":
        assert rejection(REPORT, new) == "different negation"
    body = json.loads(valid().content)
    for item in body["evidence"]:
        item["quote"] = new
    if changed == "120":
        body["affected_people_count"] = 120
    elif changed == "Cedar Hill":
        body["reported_locations"] = [changed]
    else:
        body["road_accessibility"] = "open"
    provider = Scripted(Response(json.dumps(body)))
    provider.source = "synthetic_fixture"
    result = analyze(new, provider, store=store, embedder=FakeEmbedding())
    assert result.metadata.cache.hit == "miss" and result.metadata.cache.similarity == 1.0
    assert reason in result.metadata.cache.reason and not result.metadata.duplicates
    assert len(provider.calls) == 1


def test_legacy_ledger_preserved(store):
    ledger = store.path.parent / "phase1.sqlite3"
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE attempts (id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO attempts (id) VALUES (?)", [(1,), (2,), (3,), (4,)])
    settings = Settings(GROQ_API_KEY="test", MAX_LIVE_REQUESTS=8)
    provider = GroqProvider(settings, client=object(), approved=True, ledger=ledger)
    for _ in range(4):
        provider._reserve()
    with pytest.raises(ProviderError, match="budget_exhausted"):
        provider._reserve()
