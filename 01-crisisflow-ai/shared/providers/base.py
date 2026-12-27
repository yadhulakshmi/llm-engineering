from dataclasses import dataclass
from typing import Literal, Protocol


class ProviderError(RuntimeError):
    """Public error category without request or response contents."""

    def __init__(self, category, attempts=()):
        super().__init__(category)
        self.attempts = list(attempts)


@dataclass(frozen=True)
class Response:
    content: str
    actual_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    retry_count: int = 0
    retry_errors: tuple[tuple[str, float], ...] = ()


class Provider(Protocol):
    source: Literal["synthetic_fixture", "groq", "mock"]

    def generate(self, model: str, messages: list[dict], schema: dict) -> Response: ...
