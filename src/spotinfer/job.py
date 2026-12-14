"""Job specification and input sharding.

Input is JSONL, one record per line with at least an ``id`` and a ``text``
field. A shard is a contiguous, half-open range of line numbers, so sharding
is deterministic for a given input file and never depends on scheduling.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Shard:
    shard_id: int
    start: int  # first line (inclusive)
    end: int  # last line (exclusive)

    @property
    def size(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class JobSpec:
    input_path: str
    output_dir: str
    num_shards: int | None = None
    shard_size: int | None = None
    model: dict = field(default_factory=dict)  # kwargs for model.load_model
    deadline_s: float | None = None  # SLA, seconds from job start

    def to_dict(self) -> dict:
        return asdict(self)


def count_lines(path: str | Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def plan_shards(total: int, num_shards: int | None = None, shard_size: int | None = None) -> list[Shard]:
    """Split ``total`` items into contiguous shards.

    Exactly one of ``num_shards`` / ``shard_size`` must be given. With
    ``num_shards`` the sizes differ by at most one item.
    """
    if (num_shards is None) == (shard_size is None):
        raise ValueError("give exactly one of num_shards or shard_size")
    if total <= 0:
        return []
    if shard_size is not None:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        bounds = list(range(0, total, shard_size)) + [total]
    else:
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        n = min(num_shards, total)
        base, extra = divmod(total, n)
        bounds = [0]
        for i in range(n):
            bounds.append(bounds[-1] + base + (1 if i < extra else 0))
    return [Shard(i, a, b) for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))]


def shards_for_job(spec: JobSpec) -> list[Shard]:
    return plan_shards(count_lines(spec.input_path), spec.num_shards, spec.shard_size)


def read_shard(path: str | Path, shard: Shard) -> list[dict]:
    """Read the records of one shard. Linear scan; fine for local files."""
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        idx = 0
        for line in f:
            if not line.strip():
                continue
            if idx >= shard.end:
                break
            if idx >= shard.start:
                out.append(json.loads(line))
            idx += 1
    return out


_WORDS = (
    "fast slow great awful cheap pricey stable flaky reliable broken love hate "
    "gpu cluster node queue batch model token latency spot instance retry"
).split()


def generate_dataset(path: str | Path, rows: int, seed: int = 0) -> int:
    """Write a synthetic JSONL dataset of short text records."""
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(rows):
            text = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(4, 16)))
            f.write(json.dumps({"id": i, "text": text}) + "\n")
    return rows
