"""Hand-labelled examples for offline demonstrations only."""
import json

from shared.config import ROOT
from shared.providers.base import Response


def samples():
    path = ROOT / "datasets/samples/synthetic_incidents.json"
    return {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


class FixtureProvider:
    source = "synthetic_fixture"

    def generate(self, model, messages, schema):
        report = json.loads(messages[-1]["content"])["untrusted_report"]
        row = next((item for item in samples().values() if item["report"] == report), None)
        if not row or not row["synthetic"]:
            raise ValueError("Offline extraction requires an exact synthetic sample")
        fields = {
            "reported_locations": [], "reported_datetime": None, "incident_summary": report,
            "reported_urgency_indicators": [], "infrastructure_damage": [],
            "road_accessibility": None, "electricity_availability": None,
            "medical_requirements": [], "evacuation_requirements": [],
            "reported_resource_requirements": [], "inferred_possible_requirements": [],
            "missing_information": [], "uncertainties": [], **row["expected"],
        }
        if fields["affected_people_count"] is None:
            fields["missing_information"].append("affected_people_count")
        fields["evidence"] = [
            {"field": field, "quote": report}
            for field, value in row["expected"].items()
            if value is not None and field not in {"uncertainties", "missing_information"} and value != []
        ]
        return Response(json.dumps(fields, ensure_ascii=False))
