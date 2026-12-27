import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import ROOT, Settings
from shared.embeddings import E5
from shared.fixtures import FixtureProvider, samples
from shared.pipeline import analyze
from shared.storage import Store


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows = samples()
    with TemporaryDirectory(dir=ROOT) as folder:
        store = Store(Path(folder) / "demo.db")
        embedder = E5()
        settings = Settings(DUPLICATE_THRESHOLD=0.80, SEMANTIC_THRESHOLD=0.80)
        for name in ("flood-en", "flood-en", "missing", "flood-ml"):
            meta = analyze(rows[name]["report"], FixtureProvider(), settings=settings,
                           store=store, embedder=embedder).metadata
            print(json.dumps({"synthetic": True, "sample": name, "id": str(meta.incident_id),
                              "cache": meta.cache.model_dump(mode="json"),
                              "duplicates": meta.duplicate_count, "attempts": len(meta.attempts)}))
