import sqlite3
from pathlib import Path
from time import monotonic_ns

import groq

from shared.config import ROOT, ConfigurationError, Settings
from shared.providers.base import ProviderError, Response


def inline_extraction_schema(schema):
    """Expand the extraction model's local, nonrecursive definitions for the wire."""
    definitions = schema.get("$defs", {})

    def expand(value):
        if isinstance(value, list):
            return [expand(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            return expand(definitions[value["$ref"].removeprefix("#/$defs/")])
        return {key: expand(item) for key, item in value.items() if key not in {"$defs", "title"}}

    return expand(schema)


class GroqProvider:
    source = "groq"
    strict_models = {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"}
    extraction_schema = staticmethod(inline_extraction_schema)
    inference_profile = "inline-v1:oss-low-3072"

    def __init__(self, settings: Settings, *, approved: bool = False, client=None,
                 ledger: Path = ROOT / "phase1.sqlite3"):
        key = settings.GROQ_API_KEY.get_secret_value().strip()
        if not key:
            raise ConfigurationError("Set GROQ_API_KEY in the project .env before using Groq")
        self.settings = settings
        self.approved = approved
        self.ledger = ledger
        self.client = client or groq.Groq(
            api_key=key, base_url="https://api.groq.com",
            timeout=settings.REQUEST_TIMEOUT_SECONDS, max_retries=0,
        )

    def _reserve(self):
        if not self.approved or not self.settings.MAX_LIVE_REQUESTS:
            raise ConfigurationError("Live inference requires explicit approval, verified free plan and a positive budget")
        # Commit before sending, so timeouts and separate CLI invocations count.
        try:
            db = sqlite3.connect(self.ledger)
            try:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY)")
                    used = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
                    if used >= self.settings.MAX_LIVE_REQUESTS:
                        raise ProviderError("budget_exhausted")
                    db.execute("INSERT INTO attempts DEFAULT VALUES")
            finally:
                db.close()
        except sqlite3.Error:
            raise ProviderError("budget_unavailable") from None

    def _call(self, operation):
        try:
            return operation()
        except (groq.AuthenticationError, groq.PermissionDeniedError):
            raise ProviderError("authentication") from None
        except groq.RateLimitError:
            raise ProviderError("rate_limit") from None
        except groq.APITimeoutError:
            raise ProviderError("timeout") from None
        except groq.APIConnectionError:
            raise ProviderError("network") from None
        except groq.NotFoundError:
            raise ProviderError("unsupported_model") from None
        except groq.BadRequestError as error:
            body = error.body if isinstance(error.body, dict) else {}
            details = body.get("error", body)
            code = details.get("code") if isinstance(details, dict) else None
            category = "unsupported_model" if code in ("model_not_found", "model_decommissioned") else "invalid_request"
            safe_error = ProviderError(category)
            if code in ("json_validate_failed", "invalid_json_schema", "invalid_parameter"):
                safe_error.add_note(code)
            raise safe_error from None
        except groq.GroqError:
            raise ProviderError("provider_error") from None

    def accessible_models(self):
        models = self._call(self.client.models.list)
        candidates = {self.settings.GROQ_PRIMARY_MODEL, self.settings.GROQ_FALLBACK_MODEL,
                      self.settings.GROQ_COMPARISON_MODEL}
        return sorted(item.id for item in models.data if item.id in candidates)

    def generate(self, model, messages, schema):
        if model not in self.strict_models:
            raise ProviderError("unsupported_model")
        options = {"max_completion_tokens": 1600}
        if model.startswith("openai/gpt-oss-") and "evidence" in schema.get("properties", {}):
            options.update(max_completion_tokens=3072, reasoning_effort="low", include_reasoning=False)
        retry_errors = []
        for attempt in range(self.settings.MAX_RETRIES + 1):
            try:
                self._reserve()
            except ProviderError as error:
                error.attempts = retry_errors
                raise
            started = monotonic_ns()
            try:
                completion = self._call(lambda: self.client.chat.completions.create(
                    model=model, messages=messages, **options,
                    response_format={"type": "json_schema", "json_schema": {
                        "name": "incident", "strict": True, "schema": schema,
                    }},
                ))
            except ProviderError as error:
                if str(error) in {"timeout", "network"} and attempt < self.settings.MAX_RETRIES:
                    retry_errors.append((str(error), (monotonic_ns() - started) / 1e6))
                    continue
                error.attempts = retry_errors
                raise
            if not completion.choices or completion.choices[0].finish_reason != "stop":
                raise ProviderError("incomplete_output")
            content = completion.choices[0].message.content
            if not isinstance(content, str):
                raise ProviderError("invalid_json")
            usage = completion.usage
            return Response(
                content, completion.model, getattr(usage, "prompt_tokens", None),
                getattr(usage, "completion_tokens", None), getattr(usage, "total_tokens", None),
                attempt, tuple(retry_errors),
            )
