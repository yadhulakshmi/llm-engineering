import re
import unicodedata
from collections import defaultdict
from enum import StrEnum
from typing import get_args

from shared.schemas import Evidence, Extraction


def validate_evidence(data: Extraction, report: str) -> list[str]:
    """Clear an entire field if any item lacks a matching quote."""
    quotes = defaultdict(list)
    invalid = set()
    for evidence in data.evidence:
        quote = unicodedata.normalize("NFC", evidence.quote)
        if quote.strip() and quote in report:
            quotes[evidence.field].append(quote)
        else:
            invalid.add(evidence.field)

    for field in get_args(Evidence.model_fields["field"].annotation):
        value = getattr(data, field)
        if value is None or value == [] or value == "unknown":
            continue
        support = quotes[field]
        if not support:
            invalid.add(field)
        elif isinstance(value, list) or field == "reported_datetime":
            items = value if isinstance(value, list) else [value]
            if any(not item.strip() or not any(item in quote for quote in support) for item in items):
                invalid.add(field)
        elif field == "affected_people_count":
            if not any(re.search(rf"(?<!\d){value}(?!\d)", quote) for quote in support):
                invalid.add(field)

    warnings = []
    # Preserve time information while filtering standalone temporal phrases.
    urgency = data.reported_urgency_indicators
    temporal = {"this morning", "today", "yesterday", "last night", "ഇന്ന് രാവിലെ", "ഇന്നലെ"}
    if data.reported_datetime and not re.search(r"\b(?:urgent|urgently|immediately|emergency|now)\b|ഉടൻ",
                                                data.reported_datetime, re.I):
        temporal.add(data.reported_datetime.strip().casefold())
    if "reported_urgency_indicators" not in invalid:
        kept = [item for item in urgency if item.strip().casefold() not in temporal]
        if kept != urgency:
            data.reported_urgency_indicators = kept
            warning = "reported_urgency_indicators: time alone does not establish urgency"
            warnings.append(warning)
            data.uncertainties.append(warning)
            if not kept:
                data.evidence = [item for item in data.evidence if item.field != "reported_urgency_indicators"]
    for field in sorted(invalid):
        value = getattr(data, field)
        cleared = type(value)("unknown") if isinstance(value, StrEnum) else None
        setattr(data, field, [] if isinstance(value, list) else cleared)
        warning = f"{field}: missing or inconsistent evidence"
        data.uncertainties.append(warning)
        warnings.append(warning)
    data.evidence = [item for item in data.evidence if item.field not in invalid]
    return warnings
