from time import monotonic_ns
from uuid import uuid4

from pydantic import ValidationError

from shared.config import Settings
from shared.evidence import validate_evidence
from shared.normalization import detect_language, normalize
from shared.prompts.extraction import VERSION, messages
from shared.providers.base import Provider, ProviderError
from shared.routing import Route, route
from shared.schemas import SCHEMA_VERSION, Attempt, Cache, Extraction, Incident, Metadata
from shared.storage import key_for


def elapsed(start):
    return round((monotonic_ns() - start) / 1_000_000, 3)


def generate(provider, report, language, decision, repairs, history):
    model, action = decision.model, "initial"
    context = messages(report, language)
    schema = Extraction.model_json_schema()
    if hasattr(provider, "extraction_schema"):
        schema = provider.extraction_schema(schema)
    while True:
        start = monotonic_ns()
        response = None
        error = None
        notes = []
        retry_errors = ()
        try:
            response = provider.generate(model, context, schema)
            retry_errors = response.retry_errors
            data = Extraction.model_validate_json(response.content)
        except ValidationError as exc:
            error = "invalid_json" if exc.errors()[0]["type"] == "json_invalid" else "invalid_schema"
        except ProviderError as exc:
            error = str(exc)
            retry_errors = exc.attempts
            notes = getattr(exc, "__notes__", [])
        for failure, duration in retry_errors:
            history.append(Attempt(model=model, action="retry", error=failure, latency_ms=duration))
        if error in {"budget_exhausted", "budget_unavailable"}:
            failure = ProviderError(error, history)
            for note in notes:
                failure.add_note(note)
            raise failure
        attempt = Attempt(
            model=model, action=action, error=error,
            latency_ms=max(0, elapsed(start) - sum(duration for _, duration in retry_errors)),
            actual_model=getattr(response, "actual_model", None),
            input_tokens=getattr(response, "input_tokens", None),
            output_tokens=getattr(response, "output_tokens", None),
            total_tokens=getattr(response, "total_tokens", None),
        )
        history.append(attempt)
        if not error:
            return data, sum(item.action == "retry" for item in history) or response.retry_count
        if error in {"invalid_json", "invalid_schema", "incomplete_output"} and repairs:
            repairs -= 1
            action = "repair"
            context = messages(report, language)
            context[0]["content"] += f"\nPrevious response failed {error}. Regenerate from the source alone."
        elif decision.fallback and model != decision.fallback and error in {
            "invalid_json", "invalid_schema", "incomplete_output", "timeout", "network", "unsupported_model"
        }:
            model, action = decision.fallback, "fallback"
            context = messages(report, language)
            repairs = 0
        else:
            failure = ProviderError(error, history)
            for note in notes:
                failure.add_note(note)
            raise failure


def analyze(report: str, provider: Provider, model: str | None = None, *, settings=None,
            store=None, embedder=None, bypass_cache=False) -> Incident:
    start = monotonic_ns()
    report = normalize(report)
    language = detect_language(report)
    legacy = settings is None and model is not None
    settings = settings or Settings()
    decision = (Route(model, "explicit selection") if legacy else
                route(report, language, settings, model, getattr(provider, "strict_models", None)))
    key = key_for(report, provider, decision.model, settings, VERSION, SCHEMA_VERSION)
    cache, cached, neighbors = Cache(), None, []
    vector, embedding_ms = None, 0.0
    if embedder:
        before = monotonic_ns()
        vector = embedder.embed(report)
        embedding_ms = elapsed(before)
    if store:
        cached, cache, neighbors = store.lookup(
            report, key, getattr(embedder, "identity", None), vector, settings, bypass_cache
        )
    history = []
    retries = 0
    if cached:
        extracted = cached.extraction
        if validate_evidence(extracted, report):
            cache = Cache(hit="miss", reason="cached evidence rejected", lookup_ms=cache.lookup_ms)
            cached = None
        else:
            cache.requests_avoided = int(provider.source == "groq")
    if not cached:
        try:
            extracted, retries = generate(provider, report, language, decision,
                                          0 if legacy else settings.MAX_REPAIRS, history)
        except ProviderError as error:
            if cache.similarity is not None:
                error.add_note("Semantic reuse rejected: " + cache.reason)
            raise
    warnings = validate_evidence(extracted, report)
    last = history[-1] if history else None
    metadata = Metadata(
        incident_id=uuid4(), detected_language=language, requested_model=model or "auto",
        routed_model=decision.model, routing_mode="manual" if model else "auto",
        routing_reason=decision.reason, actual_model=last.actual_model if last else None,
        prompt_version=VERSION, schema_version=SCHEMA_VERSION,
        processing_status="needs_review" if warnings else "success",
        latency_ms=elapsed(start), input_tokens=last.input_tokens if last else None,
        output_tokens=last.output_tokens if last else None, total_tokens=last.total_tokens if last else None,
        retry_count=retries, validation_warnings=warnings, source=provider.source,
        attempts=history, fallback_used=any(a.action == "fallback" for a in history),
        repair_attempts=sum(a.action == "repair" for a in history),
        inference_ms=sum(a.latency_ms for a in history),
        live_requests=len(history) if provider.source == "groq" else 0,
        embedding_ms=embedding_ms, embedding_model=getattr(embedder, "identity", None), cache=cache,
    )
    result = Incident(extraction=extracted, metadata=metadata)
    if store:
        store.save(report, result, key, vector, neighbors)
    return result
