import re
from dataclasses import dataclass

from shared.config import ConfigurationError


@dataclass(frozen=True)
class Route:
    model: str
    reason: str
    fallback: str | None = None


def route(report, language, settings, manual=None, available=None):
    primary = settings.GROQ_PRIMARY_MODEL
    secondary = settings.GROQ_FALLBACK_MODEL
    candidates = {primary, secondary, settings.GROQ_COMPARISON_MODEL}
    if available is not None:
        candidates.intersection_update(available)
    if manual is not None:
        if manual not in candidates:
            raise ConfigurationError("Manual model unavailable or lacks strict output support")
        return Route(manual, "explicit selection")
    reasons = []
    if language in {"malayalam", "mixed"}:
        reasons.append(language)
    if len(report) > 800:
        reasons.append("length over 800 characters")
    if re.search(r"\b(?:possibly|unclear|conflicting|however|but|unconfirmed)\b", report, re.I):
        reasons.append("ambiguous or conflicting wording")
    hazards = re.findall(r"\b(?:flood|storm|wildfire|landslide|earthquake|cyclone|drought)\b", report.lower())
    if len(set(hazards)) > 1:
        reasons.append("multiple hazard terms")
    selected, alternate = (secondary, primary) if reasons else (primary, secondary)
    reason = ", ".join(reasons) or "routine report"
    if selected not in candidates:
        if alternate not in candidates:
            raise ConfigurationError("No available strict-output model")
        return Route(alternate, reason + "; preferred model unavailable")
    return Route(selected, reason, alternate if alternate in candidates and alternate != selected else None)
