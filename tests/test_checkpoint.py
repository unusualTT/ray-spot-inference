import json
import os

import pytest

from spotinfer.checkpoint import (
    CheckpointManager,
    LocalStore,
    S3Store,
    shard_key,
    stage_output,
)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path / "ckpt")


def test_commit_promotes_staged_output_and_records_manifest(store):
    ck = CheckpointManager(store)
    ck.record_attempt(0)
    key, digest = stage_output(store, 0, 1, ['{"id": 0}', '{"id": 1}'])
    assert ck.commit(0, key, digest, 2)
    assert store.get(key) is None
    assert store.get(shard_key(0)) == b'{"id": 0}\n{"id": 1}\n'
    entry = json.loads(store.get("manifest.json"))["shards"]["0"]
    assert entry == {"status": "committed", "attempts": 1, "sha256": digest, "items": 2}
    assert CheckpointManager(store).is_committed(0)  # survives a driver restart


def test_duplicate_attempt_is_discarded(store):
    ck = CheckpointManager(store)
    k1, d1 = stage_output(store, 3, 1, ["a"])
    k2, d2 = stage_output(store, 3, 2, ["a"])
    assert ck.commit(3, k1, d1, 1) is True
    assert ck.commit(3, k2, d2, 1) is False
    assert store.list("staging") == []
    assert store.list("shards") == [shard_key(3)]


def test_corrupt_staged_output_is_rejected(store):
    ck = CheckpointManager(store)
    key, _ = stage_output(store, 1, 1, ["x"])
    with pytest.raises(ValueError):
        ck.commit(1, key, "0" * 64, 1)
    assert not ck.is_committed(1)


def test_tampered_final_object_is_not_trusted(store):
    ck = CheckpointManager(store)
    key, digest = stage_output(store, 2, 1, ["x"])
    ck.commit(2, key, digest, 1)
    store.put_atomic(shard_key(2), b"tampered\n")
    assert not ck.is_committed(2)


def test_put_atomic_leaves_no_partial_file_on_failure(store, monkeypatch):
    def boom(src, dst):
        raise OSError("crash during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.put_atomic("shards/shard-00009.jsonl", b"data")
    assert store.get("shards/shard-00009.jsonl") is None
    assert list((store.root / "shards").iterdir()) == []


def test_gc_staging_and_finalize(store):
    ck = CheckpointManager(store)
    stage_output(store, 5, 1, ["orphan"])  # attempt whose worker died before commit
    assert ck.gc_staging() == 1
    for sid in (1, 0):
        k, d = stage_output(store, sid, 1, [f"row{sid}"])
        ck.commit(sid, k, d, 1)
    assert ck.finalize([0, 1]) == 2
    assert store.get("predictions.jsonl") == b"row0\nrow1\n"
    with pytest.raises(RuntimeError):
        ck.finalize([0, 1, 2])


def test_s3_store_is_an_explicit_stub():
    with pytest.raises(NotImplementedError):
        S3Store("bucket").get("k")
