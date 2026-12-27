from pathlib import Path
from typing import Protocol

import numpy as np

from shared.config import ROOT

MODEL = "intfloat/multilingual-e5-small"
CACHE = ROOT / "models/hf/hub/models--intfloat--multilingual-e5-small"


class Embedder(Protocol):
    identity: str

    def embed(self, report: str) -> np.ndarray: ...


def cosine(left, right):
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Incompatible vector dimensions")
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Invalid embedding")
    return float(np.clip(left @ right / scale, -1, 1))


class E5:
    def __init__(self, directory: Path | None = None):
        if directory is None:
            try:
                revision = (CACHE / "refs/main").read_text().strip()
            except OSError:
                raise ValueError("Local E5 model unavailable") from None
            directory = CACHE / "snapshots" / revision
        self.directory = directory
        self.identity = f"{MODEL}@{directory.name}:query:mean:l2:512"
        self.model = None

    def embed(self, report):
        return self.embed_many([report])[0]

    def embed_many(self, reports):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not reports:
            return np.empty((0, 384), dtype=np.float32)
        if self.model is None:
            options = {"local_files_only": True, "trust_remote_code": False}
            self.tokenizer = AutoTokenizer.from_pretrained(self.directory, **options)
            self.model = AutoModel.from_pretrained(
                self.directory, use_safetensors=True, **options
            ).cpu().eval()
        batch = self.tokenizer(["query: " + report for report in reports],
                               padding=True, truncation=False, verbose=False, return_tensors="pt")
        if batch.input_ids.shape[1] > 512:
            raise ValueError("E5 input exceeds 512 tokens including prefix and special tokens")
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            return torch.nn.functional.normalize(pooled, dim=1).numpy()
