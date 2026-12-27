"""Explicit, single-case verification. No live calls from the offline demos."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.diagnose_groq import ledger_count
from shared.config import ROOT, Settings
from shared.fixtures import FixtureProvider, samples
from shared.pipeline import analyze
from shared.providers.base import ProviderError
from shared.providers.groq_provider import GroqProvider
from shared.storage import Store
from shared.tools import statistics


CASES = {
    "ml-live": (5, "openai/gpt-oss-120b"),
    "en-live": (6, "openai/gpt-oss-20b"),
    "tools": (8, "openai/gpt-oss-20b"),
}


def held_out():
    path = ROOT / "datasets/samples/evaluation_incidents.jsonl"
    return {row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def verify(provider, case):
    row = held_out()[case]
    if not row["synthetic"] or row["split"] != "held_out":
        raise ValueError("Expected synthetic held-out case")
    result = analyze(row["report"], provider, CASES[case][1], settings=provider.settings,
                     bypass_cache=True)
    data = result.extraction.model_dump(mode="json")
    meta = result.metadata
    checks = {key: data[key] == value for key, value in row["expected"].items()}
    checks["evidence"] = bool(data["evidence"]) and not meta.validation_warnings and all(
        item["quote"] in row["report"] for item in data["evidence"]
    )
    checks["pending"] = meta.human_review_status == "pending"
    return {"case": case, "checks": checks, "extraction": data,
            "metadata": meta.model_dump(mode="json")}


def verify_tools(provider):
    with TemporaryDirectory(dir=ROOT) as folder:
        store = Store(Path(folder) / "synthetic.db")
        for name in ("flood-en", "flood-ml", "landslide"):
            analyze(samples()[name]["report"], FixtureProvider(), store=store)
        return statistics(provider, store, CASES["tools"][1])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-case", choices=CASES, required=True)
    case = parser.parse_args().approved_case
    ceiling, _ = CASES[case]
    settings = Settings.load()
    if (settings.MAX_LIVE_REQUESTS, settings.MAX_RETRIES, settings.MAX_REPAIRS) != (ceiling, 0, 0):
        parser.error("Require approved cumulative ceiling and zero retries and repairs")
    if ledger_count() != (6 if case == "tools" else ceiling - 1):
        parser.error("Unexpected cumulative ledger count")
    try:
        provider = GroqProvider(settings, approved=True)
        if provider.client.max_retries:
            parser.error("SDK retries must be disabled")
        result = verify_tools(provider) if case == "tools" else verify(provider, case)
        print(json.dumps(result, ensure_ascii=False))
    except ProviderError as error:
        print("Provider error", str(error), getattr(error, "__notes__", []))
        print("Attempts", [attempt.model_dump_json() for attempt in error.attempts])
        return 1
    except (ValueError, OSError):
        print("Invalid configuration or synthetic input")
        return 1
    finally:
        print("Cumulative attempts", ledger_count())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
