import json
from pathlib import Path
from tempfile import TemporaryDirectory

import groq
import httpx

from shared.config import ROOT, Settings
from shared.fixtures import FixtureProvider, samples
from shared.pipeline import analyze
from shared.providers.groq_provider import GroqProvider
from shared.storage import Store
from shared.tools import NAME, statistics


def demo():
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) == 1:
            assert payload["tools"][0]["function"]["name"] == NAME
            message = {"role": "assistant", "tool_calls": [
                {"id": "mock-1", "type": "function", "function": {
                    "name": NAME, "arguments": '{"group_by":"disaster_type"}'
                }}
            ]}
        else:
            assert payload["messages"][-1]["role"] == "tool"
            assert json.loads(payload["messages"][-1]["content"]) == {"flood": 1}
            message = {"role": "assistant", "content": "One flood incident."}
        return httpx.Response(200, json={"id": "mock", "object": "chat.completion",
            "created": 0, "model": "mock", "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}
            ]})

    with TemporaryDirectory(dir=ROOT) as folder:
        store = Store(Path(folder) / "demo.db")
        analyze(samples()["flood-en"]["report"], FixtureProvider(), store=store)
        settings = Settings(GROQ_API_KEY="test", MAX_LIVE_REQUESTS=2)
        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            client = groq.Groq(api_key="test", max_retries=0, http_client=http)
            provider = GroqProvider(settings, client=client, approved=True,
                                    ledger=Path(folder) / "mock-budget.db")
            result = statistics(provider, store, settings.GROQ_PRIMARY_MODEL)
            assert len(calls) == 2
            assert samples()["flood-en"]["report"] not in json.dumps(calls)
            return {"mocked": True, "live_requests": 0, **result}
