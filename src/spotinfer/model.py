"""A tiny deterministic stand-in for an inference model.

Hashed bag-of-words features -> fixed random linear layer -> softmax. The
weights come from a seeded RNG, so every worker on every machine produces
byte-identical outputs for the same input, which is what makes idempotent
re-runs verifiable. ``latency_ms`` sleeps per item to emulate accelerator time.
"""

from __future__ import annotations

import time
import zlib

import numpy as np

LABELS = ("negative", "neutral", "positive")


class HashingClassifier:
    def __init__(self, dim: int = 256, seed: int = 7, latency_ms: float = 0.0):
        self.dim = dim
        self.latency_s = latency_ms / 1000.0
        rng = np.random.default_rng(seed)
        self.weights = rng.standard_normal((dim, len(LABELS))) / np.sqrt(dim)

    def featurize(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for tok in text.lower().split():
            h = zlib.crc32(tok.encode())
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def predict(self, record: dict) -> dict:
        if self.latency_s:
            time.sleep(self.latency_s)
        logits = self.featurize(record["text"]) @ self.weights
        p = np.exp(logits - logits.max())
        p /= p.sum()
        k = int(p.argmax())
        return {"id": record["id"], "label": LABELS[k], "score": round(float(p[k]), 6)}


def load_model(dim: int = 256, seed: int = 7, latency_ms: float = 0.0) -> HashingClassifier:
    return HashingClassifier(dim=dim, seed=seed, latency_ms=latency_ms)
