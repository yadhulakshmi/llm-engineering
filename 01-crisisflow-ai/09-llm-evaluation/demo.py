import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.verify_phase3 import held_out
from shared.batch import process
from shared.config import Settings
from shared.evaluation import evaluate
from shared.fixtures import FixtureProvider, samples
from shared.normalization import detect_language


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    labels = list(samples().values())
    for row in labels:
        row["language"] = detect_language(row["report"])
        row["tags"] = [row["id"]]
    results = process(labels, FixtureProvider(), settings=Settings(MAX_BATCH_SIZE=len(labels)),
                      bypass_cache=True)
    cases = held_out()
    print(json.dumps({"fixture_regression": evaluate(labels, results),
                      "held_out_inventory": {"records": len(cases), "languages": Counter(
                          row["language"] for row in cases.values()),
                          "offline_predictions": 0, "offline_model_metrics": None}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
