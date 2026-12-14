import pytest

from spotinfer.job import JobSpec, generate_dataset


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    generate_dataset(path, 600, seed=3)
    return path


@pytest.fixture
def make_spec(dataset, tmp_path):
    def _make(name="out", num_shards=12, latency_ms=0.0, deadline_s=None):
        return JobSpec(
            input_path=str(dataset),
            output_dir=str(tmp_path / name),
            num_shards=num_shards,
            model={"latency_ms": latency_ms},
            deadline_s=deadline_s,
        )

    return _make
