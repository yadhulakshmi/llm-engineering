from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator

SCHEMA_VERSION = "1.0.0"


class Disaster(StrEnum):
    FLOOD = "flood"
    LANDSLIDE = "landslide"
    EARTHQUAKE = "earthquake"
    WILDFIRE = "wildfire"
    CYCLONE = "cyclone"
    STORM = "storm"
    DROUGHT = "drought"
    OTHER = "other"
    UNKNOWN = "unknown"


class Humanitarian(StrEnum):
    AFFECTED = "affected_individuals"
    DAMAGE = "infrastructure_and_utility_damage"
    INJURED = "injured_or_dead_people"
    MISSING = "missing_or_found_people"
    IRRELEVANT = "not_humanitarian"
    OTHER = "other_relevant_information"
    EFFORT = "rescue_volunteering_or_donation_effort"
    CAUTION = "caution_and_advice"
    DISPLACED = "displaced_people_and_evacuations"
    SUPPORT = "sympathy_and_support"
    UNKNOWN = "unknown"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Evidence(StrictModel):
    field: Literal[
        "disaster_type", "humanitarian_category", "reported_locations", "reported_datetime",
        "reported_urgency_indicators", "affected_people_count", "infrastructure_damage",
        "road_accessibility", "electricity_availability", "medical_requirements",
        "evacuation_requirements", "reported_resource_requirements",
    ]
    quote: str


class Extraction(StrictModel):
    disaster_type: Disaster
    humanitarian_category: Humanitarian
    reported_locations: list[str]
    reported_datetime: str | None
    incident_summary: str
    reported_urgency_indicators: list[str]
    affected_people_count: int | None
    infrastructure_damage: list[str]
    road_accessibility: Literal["open", "blocked", "restricted"] | None
    electricity_availability: Literal["available", "unavailable", "intermittent"] | None
    medical_requirements: list[str]
    evacuation_requirements: list[str]
    reported_resource_requirements: list[str]
    inferred_possible_requirements: list[str]
    missing_information: list[str]
    uncertainties: list[str]
    evidence: list[Evidence]

    @field_validator("affected_people_count")
    @classmethod
    def nonnegative(cls, value):
        if value is not None and value < 0:
            raise ValueError("Negative count")
        return value

    @field_validator("incident_summary")
    @classmethod
    def summary(cls, value):
        if not value.strip() or len(value) > 600:
            raise ValueError("Expected a short summary")
        return value


class Attempt(StrictModel):
    model: str
    actual_model: str | None = None
    action: str
    error: str | None = None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class Duplicate(StrictModel):
    incident_id: UUID
    similarity: float
    matching_facts: list[str]
    reason: str = "Similar reports require human review"
    review_required: bool = True


class Cache(StrictModel):
    hit: Literal["disabled", "miss", "exact", "bypass"] = "disabled"
    source_id: UUID | None = None
    similarity: float | None = None
    reason: str = ""
    requests_avoided: int = 0
    lookup_ms: float = 0


class Metadata(StrictModel):
    incident_id: UUID
    detected_language: Literal["english", "malayalam", "mixed", "unknown"]
    requested_model: str
    actual_model: str | None
    prompt_version: str
    schema_version: str
    processing_status: Literal["success", "needs_review"]
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    retry_count: int
    human_review_status: Literal["pending"] = "pending"
    validation_warnings: list[str]
    source: Literal["synthetic_fixture", "groq", "mock"]
    routing_mode: Literal["auto", "manual"] = "manual"
    routing_reason: str = ""
    routed_model: str
    fallback_used: bool = False
    repair_attempts: int = 0
    attempts: list[Attempt] = []
    live_requests: int = 0
    inference_ms: float = 0
    embedding_ms: float = 0
    embedding_model: str | None = None
    duplicates: list[Duplicate] = []
    duplicate_count: int = 0
    cache: Cache = Cache()


class Incident(StrictModel):
    extraction: Extraction
    metadata: Metadata
