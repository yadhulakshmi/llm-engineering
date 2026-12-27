import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import ROOT
from shared.embeddings import E5, cosine


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pairs = json.loads((ROOT / "datasets/samples/embedding_pairs.json").read_text(encoding="utf-8"))
    service = E5()
    vectors = service.embed_many([text for row in pairs for text in (row["left"], row["right"])])
    assert vectors.shape == (len(pairs) * 2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    print(service.identity, service.model.device, vectors.shape)
    for index, row in enumerate(pairs):
        print(row["label"], round(cosine(*vectors[2 * index:2 * index + 2]), 6))
    assert np.allclose(service.embed(pairs[0]["left"]), vectors[0], atol=1e-5)
    try:
        service.embed("flood " * 600)
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("Overlength report accepted")
