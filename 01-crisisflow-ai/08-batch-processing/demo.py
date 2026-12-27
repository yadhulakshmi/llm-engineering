import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.batch import export_jsonl, process, read_records, summarize
from shared.config import ROOT, Settings
from shared.embeddings import E5
from shared.fixtures import FixtureProvider, samples
from shared.storage import Store


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Offline synthetic fixture processing only")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()
    records = read_records(args.input) if args.input else [
        samples()["flood-en"], samples()["flood-ml"], {"report": ""},
        samples()["flood-en"], samples()["mixed"],
    ]
    with TemporaryDirectory(dir=ROOT) as folder:
        results = process(records, FixtureProvider(), settings=Settings(),
                          store=Store(Path(folder) / "batch.db"),
                          embedder=None if args.no_embeddings else E5())
    if args.output:
        export_jsonl(results, args.output)
    print(json.dumps({"source": "synthetic_fixture", "summary": summarize(results),
                      "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
