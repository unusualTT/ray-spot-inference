# ray-spot-inference

Fault-tolerant batch LLM inference on **spot/preemptible instances**, plus a cost simulator that compares spot, on-demand and mixed fleets.

- The input is split into **shards**. Each shard is processed with per-shard **checkpoints** and committed atomically (write a temp file, then rename), so a preempted worker loses at most one shard's progress and its output is never written twice.
- **Termination notices** (the cloud's 2-minute warning) are handled by flushing a checkpoint. Killed workers are replaced, and shards are retried.
- **Deadline fallback**: if the job falls behind its deadline, the remaining shards move to on-demand workers, up to a cap.
- **Backends**: Ray (used when it is installed) or a local multiprocessing executor with the same semantics, so all the tests run without a cluster.
- **Cost simulator**: an event-driven model of a month of recurring jobs, with checkpoint intervals from the Young/Daly formulas.

## Usage

```bash
pip install -e .[dev]          # add `ray` for the Ray backend
spotinfer gen-data --rows 20000 --out data.jsonl
spotinfer run --input data.jsonl --output-dir out --shards 40 --workers 4 --ondemand 1 --preempt-rate 0.3
spotinfer simulate
pytest
```

## Results

**Run with preemptions injected** (local backend, 20,000 items, 40 shards, 4 workers, 30% chance of preemption per spot shard attempt):

- 49 attempts, 9 workers killed, 4 termination notices
- 20,000 of 20,000 items written, **0 duplicates and 0 missing**
- Wall time 4.97 s

**Simulated cost, not measured.** Assumptions: a 720-hour horizon, a 40 instance-hour job every 24 hours, an 8-hour deadline, a 65% spot discount, and an MTBF of 20 hours.

| Strategy | Cost | Savings | p95 job hours | SLA hit | Preemptions |
|---|---:|---:|---:|---:|---:|
| on-demand | 1228.0 | 0% | 5.12 | 100% | 0 |
| spot | 437.9 | 64.3% | 5.28 | 100% | 53 |
| mixed | 645.5 | 47.4% | 5.43 | 100% | 62 |
| spot + fallback | 441.7 | 64.0% | 5.43 | 100% | 77 |

Spot with an on-demand deadline fallback keeps almost all of the savings and adds a guard against bad preemption streaks.

## License

MIT
