"""Sequential processing with per-row failures and explicit result provenance."""
import csv
import io
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from time import monotonic_ns

from shared.config import ConfigurationError, Settings
from shared.normalization import detect_language, normalize
from shared.pipeline import analyze
from shared.providers.base import ProviderError
from shared.routing import route


def parse_records(stream, suffix):
    if suffix.lower() == ".csv":
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "report" not in reader.fieldnames:
            raise ValueError("CSV requires a report column")
        yield from reader
    elif suffix.lower() == ".jsonl":
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None
    else:
        raise ValueError("Expected CSV or JSONL")


def read_records(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from parse_records(stream, path.suffix)


def read_upload(filename, content, limit):
    if len(content) > 1_048_576:
        raise ValueError("Upload exceeds 1 MB")
    stream = io.StringIO(content.decode("utf-8-sig"), newline="")
    rows = list(islice(parse_records(stream, Path(filename).suffix), limit + 1))
    if not rows or len(rows) > limit:
        raise ValueError(f"Upload must contain 1 to {limit} rows")
    return rows


def jsonl_text(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def process(records, provider, *, settings=None, store=None, embedder=None, model=None,
            bypass_cache=False):
    settings = settings or Settings()
    rows = list(islice(records, settings.MAX_BATCH_SIZE + 1))
    if len(rows) > settings.MAX_BATCH_SIZE:
        raise ValueError("Batch exceeds configured limit")
    results = []
    stopped = None
    for index, row in enumerate(rows, 1):
        start = monotonic_ns()
        item = {"row": index, "source": provider.source, "status": "failed", "attempts": [],
                "synthetic": isinstance(row, dict) and row.get("synthetic") is True}
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            item["id"] = row["id"]
        try:
            if not isinstance(row, dict) or "report" not in row or None in row:
                raise ValueError("Invalid record")
            report = normalize(row["report"])
            language = detect_language(report)
            item["language"] = language
            decision = route(report, language, settings, model, getattr(provider, "strict_models", None))
            item.update(routed_model=decision.model, routing_reason=decision.reason)
            if stopped:
                item.update(status="skipped", error=stopped)
            else:
                result = analyze(report, provider, model, settings=settings, store=store,
                                 embedder=embedder, bypass_cache=bypass_cache)
                meta = result.metadata.model_dump(mode="json")
                item.update(status=meta["processing_status"], synthetic=provider.source == "synthetic_fixture"
                            or item["synthetic"], extraction=result.extraction.model_dump(mode="json"),
                            metadata=meta, attempts=meta["attempts"])
        except ProviderError as error:
            item.update(error=str(error), attempts=[a.model_dump(mode="json") for a in error.attempts])
            if str(error) in {"budget_exhausted", "budget_unavailable", "authentication", "rate_limit"}:
                stopped = str(error)
        except ConfigurationError:
            stopped = "configuration_error"
            item["error"] = stopped
        except ValueError:
            item["error"] = "unsupported_fixture" if provider.source == "synthetic_fixture" and "language" in item else "invalid_record"
        item["latency_ms"] = round((monotonic_ns() - start) / 1e6, 3)
        results.append(item)
    return results


def summarize(results):
    attempts = [a for row in results for a in row["attempts"]]
    tokens = [a["total_tokens"] for a in attempts if a["total_tokens"] is not None]
    return {
        "records": len(results), "status": dict(Counter(r["status"] for r in results)),
        "languages": dict(Counter(r.get("language", "unavailable") for r in results)),
        "exact_hits": sum(r.get("metadata", {}).get("cache", {}).get("hit") == "exact" for r in results),
        "duplicate_suggestions": sum(r.get("metadata", {}).get("duplicate_count", 0) for r in results),
        "live_requests": sum(len(r["attempts"]) for r in results if r["source"] == "groq"),
        "total_tokens": sum(tokens) if tokens else None, "measured_token_attempts": len(tokens),
        "attempts": len(attempts), "latency_ms": round(sum(r["latency_ms"] for r in results), 3),
    }


def export_jsonl(results, path: Path):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(jsonl_text(results))
