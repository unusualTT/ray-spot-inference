import pytest

from spotinfer.job import count_lines, plan_shards, read_shard


@pytest.mark.parametrize("total,n", [(10, 3), (100, 7), (5, 8), (32, 32), (1, 1)])
def test_plan_shards_partitions_range(total, n):
    shards = plan_shards(total, num_shards=n)
    assert shards[0].start == 0 and shards[-1].end == total
    assert all(a.end == b.start for a, b in zip(shards, shards[1:], strict=False))
    sizes = [s.size for s in shards]
    assert max(sizes) - min(sizes) <= 1 and min(sizes) >= 1
    assert [s.shard_id for s in shards] == list(range(len(shards)))


def test_plan_by_shard_size():
    assert [s.size for s in plan_shards(10, shard_size=4)] == [4, 4, 2]


def test_plan_shards_validates_arguments():
    with pytest.raises(ValueError):
        plan_shards(10)
    with pytest.raises(ValueError):
        plan_shards(10, num_shards=2, shard_size=2)
    assert plan_shards(0, num_shards=4) == []


def test_read_shards_reassemble_dataset(dataset):
    total = count_lines(dataset)
    ids = [r["id"] for s in plan_shards(total, num_shards=7) for r in read_shard(dataset, s)]
    assert ids == list(range(total))
