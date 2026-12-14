"""Per-shard checkpoint store with atomic, idempotent output commits.

Protocol
--------
1. A worker writes the full output of a shard attempt to a unique *staging*
   key (``staging/shard-00007.a2.<nonce>.jsonl``) and returns its sha256.
2. The driver -- the only writer of the manifest -- commits the attempt by
   atomically renaming the staging object to the deterministic final key
   ``shards/shard-00007.jsonl`` and recording ``committed`` + hash in the
   manifest (itself written via temp file + rename).
3. If a shard is already committed, a late or duplicate attempt is discarded.

A crash at any point leaves either no final object, or a final object that
the next run re-validates against the manifest hash. Staging debris is
garbage-collected at startup. Final output is therefore exactly-once per
shard regardless of how many attempts ran.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Protocol

MANIFEST_KEY = "manifest.json"


class StateStore(Protocol):
    def put_atomic(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes | None: ...
    def rename(self, src: str, dst: str) -> None: ...
    def delete(self, key: str) -> None: ...
    def list(self, prefix: str) -> list[str]: ...


class LocalStore:
    """Directory-backed store. ``os.replace`` gives atomic rename on POSIX."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.root / key

    def put_atomic(self, key: str, data: bytes) -> None:
        dst = self._p(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dst)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def get(self, key: str) -> bytes | None:
        try:
            return self._p(key).read_bytes()
        except FileNotFoundError:
            return None

    def rename(self, src: str, dst: str) -> None:
        self._p(dst).parent.mkdir(parents=True, exist_ok=True)
        os.replace(self._p(src), self._p(dst))

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self._p(prefix)
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())


class S3Store:
    """Interface stub for an S3-compatible object store (not implemented).

    Mapping: ``put_atomic`` -> PutObject (single PUT is atomic), ``rename`` ->
    CopyObject + DeleteObject (safe because final keys are deterministic and
    content-addressed in the manifest), ``list`` -> ListObjectsV2. The
    manifest would use a conditional PUT (If-Match on ETag) to stay
    single-writer.
    """

    def __init__(self, bucket: str, prefix: str = ""):
        self.bucket, self.prefix = bucket, prefix

    def _todo(self, *_a, **_k):
        raise NotImplementedError("S3Store is an interface stub")

    put_atomic = get = rename = delete = list = _todo


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard_key(shard_id: int) -> str:
    return f"shards/shard-{shard_id:05d}.jsonl"


def staging_key(shard_id: int, attempt: int) -> str:
    return f"staging/shard-{shard_id:05d}.a{attempt}.{uuid.uuid4().hex[:8]}.jsonl"


def stage_output(store: StateStore, shard_id: int, attempt: int, lines: list[str]) -> tuple[str, str]:
    """Worker side: write an attempt's output to staging. Returns (key, sha)."""
    data = "".join(line + "\n" for line in lines).encode()
    key = staging_key(shard_id, attempt)
    store.put_atomic(key, data)
    return key, sha256(data)


class CheckpointManager:
    """Driver-side view of the manifest. Not safe for concurrent writers."""

    def __init__(self, store: StateStore):
        self.store = store
        raw = store.get(MANIFEST_KEY)
        self.manifest: dict = json.loads(raw) if raw else {"version": 1, "shards": {}}

    def _entry(self, shard_id: int) -> dict:
        return self.manifest["shards"].setdefault(str(shard_id), {"status": "pending", "attempts": 0})

    def _save(self) -> None:
        self.store.put_atomic(MANIFEST_KEY, json.dumps(self.manifest, indent=1).encode())

    def gc_staging(self) -> int:
        keys = self.store.list("staging")
        for k in keys:
            self.store.delete(k)
        return len(keys)

    def is_committed(self, shard_id: int) -> bool:
        e = self.manifest["shards"].get(str(shard_id))
        if not e or e["status"] != "committed":
            return False
        data = self.store.get(shard_key(shard_id))
        return data is not None and sha256(data) == e["sha256"]

    def attempts(self, shard_id: int) -> int:
        return self._entry(shard_id)["attempts"]

    def record_attempt(self, shard_id: int, status: str = "running") -> int:
        e = self._entry(shard_id)
        e["attempts"] += 1
        e["status"] = status
        self._save()
        return e["attempts"]

    def mark(self, shard_id: int, status: str) -> None:
        e = self._entry(shard_id)
        if e["status"] != "committed":
            e["status"] = status
            self._save()

    def commit(self, shard_id: int, staged: str, digest: str, items: int) -> bool:
        """Promote a staged attempt. Returns False if it was a duplicate."""
        if self.is_committed(shard_id):
            self.store.delete(staged)
            return False
        data = self.store.get(staged)
        if data is None or sha256(data) != digest:
            raise ValueError(f"staged output for shard {shard_id} is missing or corrupt")
        self.store.rename(staged, shard_key(shard_id))
        e = self._entry(shard_id)
        e.update(status="committed", sha256=digest, items=items)
        self._save()
        return True

    def finalize(self, shard_ids: list[int], key: str = "predictions.jsonl") -> int:
        """Concatenate committed shards in order into one output object."""
        parts = []
        for sid in sorted(shard_ids):
            if not self.is_committed(sid):
                raise RuntimeError(f"shard {sid} is not committed")
            parts.append(self.store.get(shard_key(sid)))
        data = b"".join(parts)
        self.store.put_atomic(key, data)
        return data.count(b"\n")
