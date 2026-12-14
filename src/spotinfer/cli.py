"""Command-line interface: ``spotinfer gen-data | run | simulate``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields

from . import costsim
from .executors import make_executor
from .job import JobSpec, generate_dataset
from .preemption import PreemptionInjector
from .runner import Runner


def _gen(a) -> int:
    n = generate_dataset(a.out, a.rows, a.seed)
    print(f"wrote {n} rows to {a.out}")
    return 0


def _run(a) -> int:
    spec = JobSpec(
        input_path=a.input,
        output_dir=a.output_dir,
        num_shards=a.shards,
        model={"latency_ms": a.latency_ms},
        deadline_s=a.deadline_s,
    )
    spot = a.workers - a.ondemand
    if spot < 0:
        raise SystemExit("--ondemand cannot exceed --workers")
    ex = make_executor(a.backend)

    def log(e: dict) -> None:
        if a.verbose or e["event"] not in ("dispatch", "committed", "worker_ready"):
            print(json.dumps(e), file=sys.stderr)

    try:
        rep = Runner(
            spec,
            ex,
            spot_workers=spot,
            ondemand_workers=a.ondemand,
            max_ondemand=a.max_ondemand,
            injector=PreemptionInjector(a.preempt_rate, seed=a.seed),
            notice_s=a.notice_s,
            on_event=log,
            seed=a.seed,
        ).run()
    finally:
        ex.shutdown(stop_ray=True)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.finished and rep.duplicates_in_output == 0 and rep.missing_in_output == 0 else 1


def _simulate(a) -> int:
    kw = {f.name: getattr(a, f.name) for f in fields(costsim.SimConfig) if hasattr(a, f.name)}
    cfg = costsim.SimConfig(**kw)
    mtbf = 1.0 / cfg.preempt_per_h if cfg.preempt_per_h > 0 else float("inf")
    print(
        f"SIMULATED: {cfg.horizon_h:g}h horizon, job every {cfg.job_interval_h:g}h, "
        f"{cfg.job_work_h:g} instance-h/job, deadline {cfg.deadline_h:g}h, {cfg.workers} workers"
    )
    print(
        f"spot discount {cfg.spot_discount:.0%}, preemptions/h {cfg.preempt_per_h:g} "
        f"(MTBF {mtbf:.1f}h), restart {cfg.restart_h:g}h, checkpoint cost {cfg.checkpoint_cost_h:g}h"
    )
    if mtbf != float("inf"):
        print(
            f"checkpoint interval: Young {costsim.young_interval(cfg.checkpoint_cost_h, mtbf):.3f}h, "
            f"Daly {costsim.daly_interval(cfg.checkpoint_cost_h, mtbf):.3f}h, "
            f"used {cfg.interval():.3f}h"
        )
    print(costsim.format_table(costsim.run_simulation(cfg)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spotinfer", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-data", help="write a synthetic JSONL dataset")
    g.add_argument("--rows", type=int, default=50_000)
    g.add_argument("--out", default="data.jsonl")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=_gen)

    r = sub.add_parser("run", help="run a fault-tolerant batch inference job")
    r.add_argument("--input", required=True)
    r.add_argument("--output-dir", default="out")
    r.add_argument("--shards", type=int, default=32)
    r.add_argument("--workers", type=int, default=4, help="initial workers (spot + on-demand)")
    r.add_argument("--ondemand", type=int, default=0, help="of --workers, how many are on-demand")
    r.add_argument("--max-ondemand", type=int, default=2, help="on-demand cap for deadline fallback")
    r.add_argument("--preempt-rate", type=float, default=0.0, help="P(preemption) per spot shard attempt")
    r.add_argument("--notice-s", type=float, default=2.0, help="termination notice window (cloud: 120)")
    r.add_argument("--latency-ms", type=float, default=1.0, help="emulated per-item model latency")
    r.add_argument("--deadline-s", type=float, default=None)
    r.add_argument("--backend", choices=("auto", "ray", "local"), default="auto")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=_run)

    s = sub.add_parser("simulate", help="compare fleet mixes (simulated)")
    d = costsim.SimConfig()
    s.add_argument("--hours", dest="horizon_h", type=float, default=d.horizon_h)
    s.add_argument("--job-interval", dest="job_interval_h", type=float, default=d.job_interval_h)
    s.add_argument("--job-hours", dest="job_work_h", type=float, default=d.job_work_h)
    s.add_argument("--deadline-hours", dest="deadline_h", type=float, default=d.deadline_h)
    s.add_argument("--workers", type=int, default=d.workers)
    s.add_argument("--spot-discount", type=float, default=d.spot_discount)
    s.add_argument("--preempt-per-hour", dest="preempt_per_h", type=float, default=d.preempt_per_h)
    s.add_argument("--restart-hours", dest="restart_h", type=float, default=d.restart_h)
    s.add_argument("--checkpoint-cost", dest="checkpoint_cost_h", type=float, default=d.checkpoint_cost_h)
    s.add_argument("--checkpoint-interval", dest="checkpoint_h", type=float, default=None)
    s.add_argument(
        "--mixed-ondemand", dest="mixed_ondemand_fraction", type=float, default=d.mixed_ondemand_fraction
    )
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_simulate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
