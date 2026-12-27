"""Local workspace operations shared by the Streamlit pages."""
import sqlite3
from contextlib import closing
from threading import Lock

from shared.batch import process
from shared.config import ROOT, ConfigurationError, Settings
from shared.embeddings import E5
from shared.evaluation import evaluate
from shared.fixtures import FixtureProvider, samples
from shared.normalization import detect_language, normalize
from shared.pipeline import analyze
from shared.providers.base import ProviderError
from shared.providers.groq_provider import GroqProvider
from shared.routing import route
from shared.storage import Store

LEDGER = ROOT / "phase1.sqlite3"
DATABASE = ROOT / "incidents.sqlite3"
LIMIT = 8
LIVE_CASES = {6: ("flood-en", "openai/gpt-oss-20b"), 7: ("flood-ml", "openai/gpt-oss-120b")}


def attempts_used(path=LEDGER):
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT count(*) FROM attempts").fetchone()[0]


def budget(settings, used):
    remaining = max(0, LIMIT - used) if used is not None else None
    active = used in LIVE_CASES and settings.MAX_LIVE_REQUESTS == used + 1
    return {"used": used, "remaining": remaining, "configured": settings.MAX_LIVE_REQUESTS,
            "available": int(active), "scope": LIVE_CASES.get(used)}


class LocalEmbeddings:
    """Serialize lazy initialization and CPU inference across Streamlit sessions."""

    def __init__(self):
        self.service = E5()
        self.identity = self.service.identity
        self.lock = Lock()

    def embed(self, report):
        with self.lock:
            return self.service.embed(report)


def analyze_incident(report, model, settings, store, *, live=False, confirmed=False,
                     embedder=None, ledger=LEDGER):
    text = normalize(report)
    decision = route(text, detect_language(text), settings, model, GroqProvider.strict_models)
    if not live:
        if text not in {row["report"] for row in samples().values()}:
            raise ValueError("Offline mode supports only the ten synthetic examples.")
        return analyze(text, FixtureProvider(), model, settings=settings, store=store, embedder=embedder)
    current = budget(settings, attempts_used(ledger))
    if not confirmed or not current["available"]:
        raise ConfigurationError("A single approved request and explicit confirmation are required.")
    sample, approved_model = current["scope"]
    if text != samples()[sample]["report"] or decision.model != approved_model:
        raise ConfigurationError("The selected report or model is outside the approved scope.")
    guarded = settings.model_copy(update={"MAX_RETRIES": 0, "MAX_REPAIRS": 0})
    provider = GroqProvider(guarded, approved=True, ledger=ledger)
    try:
        return analyze(text, provider, decision.model, settings=guarded, store=store,
                       embedder=embedder, bypass_cache=True)
    except ProviderError as error:
        category = "json_validate_failed" if "json_validate_failed" in getattr(error, "__notes__", []) else str(error)
        store.record_failure(category, decision.model, sum(a.latency_ms for a in error.attempts))
        raise


def failure_message(error):
    if isinstance(error, ProviderError):
        if "json_validate_failed" in getattr(error, "__notes__", []):
            return "Groq rejected the structured JSON response. No extraction was saved."
        messages = {
            "authentication": "Groq authentication failed.",
            "budget_exhausted": "The approved request budget is exhausted.",
            "rate_limit": "Groq rate limit reached.",
            "timeout": "The provider timed out.",
            "network": "The provider could not be reached.",
            "invalid_schema": "The response failed schema validation.",
            "invalid_json": "The response was not valid JSON.",
        }
        return messages.get(str(error), "The provider rejected the request. No extraction was saved.")
    if isinstance(error, ConfigurationError):
        return "Check the configured budget, synthetic example, model and approval."
    if isinstance(error, ValueError):
        return "Use a supported synthetic example and a valid report of up to 4,000 characters."
    return "The local workspace could not complete the operation."


def regression():
    rows = list(samples().values())
    for row in rows:
        row.update(language=detect_language(row["report"]), tags=[row["id"]])
    results = process(rows, FixtureProvider(), settings=Settings(MAX_BATCH_SIZE=len(rows)), bypass_cache=True)
    return evaluate(rows, results)


def registry_rows(records):
    return [{"Incident": str(row["result"].metadata.incident_id), "Created (UTC)": row["created"],
             "Disaster": row["result"].extraction.disaster_type.value,
             "Language": row["result"].metadata.detected_language,
             "Location": ", ".join(row["result"].extraction.reported_locations) or "Unknown",
             "Review": row["review"].replace("_", " "), "Source": row["result"].metadata.source}
            for row in records]
