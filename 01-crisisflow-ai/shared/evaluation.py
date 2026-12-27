"""Score labelled observations without mixing fixture and live providers."""
from collections import Counter
from statistics import mean

from sklearn.metrics import precision_recall_fscore_support

from shared.batch import summarize


def rate(values):
    total = len(values)
    return {"correct": sum(values), "n": total, "value": sum(values) / total if total else None}


def classification(pairs, field):
    truth = [label["expected"][field] for label, _ in pairs]
    predictions = [item.get("extraction", {}).get(field, "__failed__") for _, item in pairs]
    labels = sorted(set(truth) | (set(predictions) - {"__failed__"}))
    result = {"accuracy": rate([a == b for a, b in zip(truth, predictions)]),
              "n": len(truth), "classes": len(labels), "macro_precision": None,
              "macro_recall": None, "macro_f1": None}
    if any("extraction" in item for _, item in pairs):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predictions, average="macro", labels=labels, zero_division=0)
        result.update(macro_precision=float(precision), macro_recall=float(recall), macro_f1=float(f1))
    return result


def evaluate(labels, results):
    if len(labels) != len(results):
        raise ValueError("One result required per label")
    sources = {item["source"] for item in results}
    if len(sources) > 1:
        raise ValueError("Evaluate each provider source separately")
    pairs = list(zip(labels, results))
    if any(label["id"] != item.get("id") for label, item in pairs):
        raise ValueError("Label and result IDs must match")
    fields = {}
    languages = {}
    for label, item in pairs:
        prediction = item.get("extraction", {})
        for key, expected in label["expected"].items():
            fields.setdefault(key, []).append(key in prediction and prediction[key] == expected)
        languages.setdefault(label["language"], []).append((label, item))
    attempts = [attempt for result in results for attempt in result["attempts"]]
    parsed = [a for a in attempts if a.get("error") in (None, "invalid_schema", "invalid_json")]
    valid = [item for item in results if "extraction" in item]
    evidence = [not item["metadata"]["validation_warnings"] for item in valid]

    def case_rate(tag):
        cases = [(label, item) for label, item in pairs if tag in label.get("tags", [])]
        return rate([all(item.get("extraction", {}).get(key, object()) == value
                         for key, value in label["expected"].items())
                     and item.get("metadata", {}).get("human_review_status") == "pending"
                     for label, item in cases])

    def missing(item, key):
        return key in item.get("extraction", {}) and item["extraction"][key] is None

    missing_checks = [missing(item, key) for label, item in pairs
                      for key, value in label["expected"].items() if value is None]
    summary = summarize(results)
    return {
        "source": next(iter(sources), None), "records": len(pairs),
        "json_validity": rate([a["error"] != "invalid_json" for a in parsed]),
        "schema_validity": rate([a["error"] is None for a in parsed]),
        "disaster": classification(pairs, "disaster_type"),
        "humanitarian": classification(pairs, "humanitarian_category"),
        "field_matches": {key: rate(values) for key, values in fields.items()},
        "all_fields": rate([v for values in fields.values() for v in values]),
        "missing_values": rate(missing_checks), "negation": case_rate("negation"),
        "injection": case_rate("injection"), "evidence_without_warnings": rate(evidence),
        "languages": {language: {"n": len(group), "disaster": classification(group, "disaster_type"),
                                "humanitarian": classification(group, "humanitarian_category")}
                      for language, group in languages.items()},
        "batch": summary,
        "latency_ms": {"n": len(results), "mean": mean(r["latency_ms"] for r in results) if results else None},
        "cache": dict(Counter(r["metadata"]["cache"]["hit"] for r in valid)),
    }
