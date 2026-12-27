import json
import sqlite3
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from shared.providers.base import ProviderError


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group_by: Literal["disaster_type", "human_review_status"]


NAME = "get_incident_statistics"
TOOL = {"type": "function", "function": {
    "name": NAME, "description": "Count stored incidents grouped by category or review status.",
    "parameters": Arguments.model_json_schema(),
}}


def execute(store, name, arguments):
    if name != NAME:
        raise ProviderError("unknown_tool")
    try:
        params = Arguments.model_validate_json(arguments)
    except ValidationError:
        raise ProviderError("invalid_tool_arguments") from None
    field = {"disaster_type": "$.extraction.disaster_type",
             "human_review_status": "$.metadata.human_review_status"}[params.group_by]
    with closing(sqlite3.connect(store.path.as_uri() + "?mode=ro", uri=True)) as db:
        counts = db.execute("SELECT json_extract(result, ?), count(*) FROM incidents GROUP BY 1",
                            (field,)).fetchall()
    return dict(counts)


def statistics(provider, store, model):
    """One tool request and one answer. No report text or free-form user input."""
    if model not in provider.strict_models:
        raise ProviderError("unsupported_model")
    messages = [{"role": "system", "content": "Summarize aggregate counts only. Never direct emergency actions."},
                {"role": "user", "content": "Use the statistics tool to count incidents by disaster_type."}]
    usage = []

    def call(**options):
        provider._reserve()
        result = provider._call(lambda: provider.client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=400, **options))
        usage.append(getattr(result.usage, "total_tokens", None))
        if not result.choices:
            raise ProviderError("incomplete_output")
        return result.choices[0].message

    response = call(tools=[TOOL], tool_choice="required", parallel_tool_calls=False)
    if not response.tool_calls or len(response.tool_calls) != 1:
        raise ProviderError("invalid_tool_count")
    request = response.tool_calls[0]
    counts = execute(store, request.function.name, request.function.arguments)
    messages.append({"role": "assistant", "tool_calls": [request.model_dump(exclude_none=True)]})
    messages.append({"role": "tool", "tool_call_id": request.id, "content": json.dumps(counts)})
    answer = call()
    if answer.tool_calls or not answer.content:
        raise ProviderError("invalid_tool_response")
    return {"counts": counts, "answer": answer.content, "total_tokens_per_attempt": usage}
