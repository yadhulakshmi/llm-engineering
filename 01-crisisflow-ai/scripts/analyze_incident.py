"""Run with python -m scripts.analyze_incident from the project root."""
import argparse
import json
import sys

from shared.config import ROOT, ConfigurationError, Settings
from shared.embeddings import E5
from shared.storage import Store
from shared.fixtures import FixtureProvider, samples
from shared.normalization import detect_language, normalize
from shared.pipeline import analyze
from shared.prompts.extraction import VERSION, messages
from shared.providers.base import ProviderError
from shared.providers.groq_provider import GroqProvider
from shared.schemas import SCHEMA_VERSION, Extraction


def main(demo="extraction"):
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Offline synthetic fixtures by default")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--sample", choices=samples())
    inputs.add_argument("--report")
    inputs.add_argument("--stdin", action="store_true")
    inputs.add_argument("--list-models", action="store_true", help="Request Groq model IDs only")
    parser.add_argument("--live", action="store_true", help="Use Groq instead of a fixture")
    parser.add_argument("--model", help="Manually select a configured model ID")
    parser.add_argument("--persist", action="store_true", help="Store report and extraction locally")
    parser.add_argument("--embeddings", action="store_true", help="Use local E5 with persistence")
    parser.add_argument("--bypass-cache", action="store_true", help="Force fresh extraction")
    parser.add_argument("--approved-free-plan", action="store_true",
                        help="Confirm verified account access, free plan and explicit budget approval")
    args = parser.parse_args()
    try:
        settings = Settings.load()
        if args.list_models:
            output = {"accessible_candidates": GroqProvider(settings).accessible_models()}
        else:
            sample = args.sample or ("flood-ml" if demo == "extraction" else "flood-en")
            report = samples()[sample]["report"]
            if args.stdin:
                report = sys.stdin.read(4001)
            elif args.report is not None:
                report = args.report
            report = normalize(report)
            output = {"synthetic": not (args.stdin or args.report is not None)}
            if demo == "prompt":
                output.update(prompt_version=VERSION, messages=messages(report, detect_language(report)))
            if demo == "schema":
                output.update(schema_version=SCHEMA_VERSION, schema=Extraction.model_json_schema())
            if args.live or demo != "prompt":
                provider = (GroqProvider(settings, approved=args.approved_free_plan)
                            if args.live else FixtureProvider())
                store = Store(ROOT / "incidents.sqlite3") if args.persist or args.embeddings else None
                result = analyze(report, provider, args.model, settings=settings, store=store,
                                 embedder=E5() if args.embeddings else None,
                                 bypass_cache=args.bypass_cache)
                output.update(result.model_dump(mode="json"))
        print(json.dumps(output, ensure_ascii=False, indent=2))
    except (ConfigurationError, ProviderError, ValueError) as error:
        details = {"error": str(error)}
        if isinstance(error, ProviderError):
            details["attempts"] = [a.model_dump() for a in error.attempts]
            details["notes"] = getattr(error, "__notes__", [])
        print(json.dumps(details), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
