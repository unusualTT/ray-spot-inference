"""Discrete-time cost / SLA simulator for on-demand, spot and mixed fleets.

Model (deliberately simple; see README for assumptions)
------------------------------------------------------
* A recurring batch job of ``job_work_h`` instance-hours arrives every
  ``job_interval_h`` over a ``horizon_h`` window and must finish within
  ``deadline_h``.
* ``workers`` instances process it in parallel. Spot instances are
  preempted as a Poisson process with rate ``preempt_per_h``; a preempted
  instance loses work since its last checkpoint and its replacement needs
  ``restart_h`` before it is productive (billed).
* Every ``checkpoint_h`` of productive work an instance spends
  ``checkpoint_cost_h`` writing a checkpoint (billed, not productive).
* Spot price = on-demand price * (1 - ``spot_discount``).
* ``spot+fallback`` starts all-spot and, once the projected finish exceeds the
  deadline, replaces each subsequently preempted spot instance with an
  on-demand one (the same policy the runner implements).

Optimal checkpoint interval
---------------------------
Young (1974): tau = sqrt(2 * C * M), with C the checkpoint cost and M the mean
time between failures. Daly (2006) gives the higher-order estimate
tau = sqrt(2CM) * (1 + sqrt(C/(2M))/3 + C/(18M)) - C, for C < 2M.

  J. W. Young, "A first order approximation to the optimum checkpoint
  interval", Communications of the ACM 17(9):530-531, 1974.
  J. T. Daly, "A higher order estimate of the optimum checkpoint interval for
  restart dumps", Future Generation Computer Systems 22(3):303-312, 2006.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def young_interval(checkpoint_cost: float, mtbf: float) -> float:
    return math.sqrt(2.0 * checkpoint_cost * mtbf)


def daly_interval(checkpoint_cost: float, mtbf: float) -> float:
    c, m = checkpoint_cost, mtbf
    if c >= 2.0 * m:
        return m
    r = c / (2.0 * m)
    return math.sqrt(2.0 * c * m) * (1.0 + math.sqrt(r) / 3.0 + r / 9.0) - c


@dataclass
class SimConfig:
    horizon_h: float = 720.0
    job_interval_h: float = 24.0
    job_work_h: float = 40.0
    deadline_h: float = 8.0
    workers: int = 8
    ondemand_price: float = 1.0  # $ per instance-hour (normalised)
    spot_discount: float = 0.65
    preempt_per_h: float = 0.05
    restart_h: float = 0.1
    checkpoint_cost_h: float = 0.01
    checkpoint_h: float | None = None  # None -> Daly optimum
    mixed_ondemand_fraction: float = 0.25
    dt_h: float = 1.0 / 60.0
    seed: int = 0

    def interval(self) -> float:
        if self.checkpoint_h is not None:
            return self.checkpoint_h
        if self.preempt_per_h <= 0:
            return float("inf")
        return daly_interval(self.checkpoint_cost_h, 1.0 / self.preempt_per_h)


STRATEGIES = ("on-demand", "spot", "mixed", "spot+fallback")


def simulate_job(cfg: SimConfig, strategy: str, rng: np.random.Generator) -> dict:
    """Simulate one job. Returns cost, completion time and preemption count."""
    w = cfg.workers
    n_od = {"on-demand": w, "mixed": round(w * cfg.mixed_ondemand_fraction)}.get(strategy, 0)
    is_spot = np.array([i >= n_od for i in range(w)])
    spot_price = cfg.ondemand_price * (1.0 - cfg.spot_discount)
    tau = cfg.interval()
    down = np.zeros(w)  # remaining restart time
    since_ckpt = np.zeros(w)  # productive work not yet checkpointed
    ckpt_busy = np.zeros(w)  # remaining checkpoint-writing time
    committed = 0.0
    t = cost = 0.0
    preemptions = 0
    fallback = False
    p_preempt = 1.0 - math.exp(-cfg.preempt_per_h * cfg.dt_h)
    limit = cfg.deadline_h * 20 + 10 * cfg.job_work_h  # safety stop
    while committed + since_ckpt.sum() < cfg.job_work_h - 1e-9 and t < limit:
        dt = cfg.dt_h
        cost += dt * np.where(is_spot, spot_price, cfg.ondemand_price).sum()
        hit = is_spot & (down <= 0) & (rng.random(w) < p_preempt)
        if hit.any():
            preemptions += int(hit.sum())
            since_ckpt[hit] = 0.0
            ckpt_busy[hit] = 0.0
            down[hit] = cfg.restart_h
            if fallback:
                is_spot = is_spot & ~hit
        up = down <= 0
        writing = up & (ckpt_busy > 0)
        working = up & ~writing
        ckpt_busy[writing] -= dt
        done_writing = writing & (ckpt_busy <= 0)
        committed += since_ckpt[done_writing].sum()
        since_ckpt[done_writing] = 0.0
        since_ckpt[working] += dt
        start = working & (since_ckpt >= tau)
        ckpt_busy[start] = cfg.checkpoint_cost_h
        down[~up] -= dt
        t += dt
        if strategy == "spot+fallback" and not fallback:
            left = cfg.job_work_h - committed - since_ckpt.sum()
            eff = max(1e-9, up.sum() - 0.5 * cfg.preempt_per_h * is_spot.sum() * tau)
            fallback = t + left / eff > cfg.deadline_h
    return {"cost": cost, "hours": t, "preemptions": preemptions}


def run_simulation(cfg: SimConfig, strategies=STRATEGIES) -> list[dict]:
    n_jobs = max(1, int(cfg.horizon_h // cfg.job_interval_h))
    rows = []
    for k, strat in enumerate(strategies):
        rng = np.random.default_rng([cfg.seed, k])
        jobs = [simulate_job(cfg, strat, rng) for _ in range(n_jobs)]
        hours = np.array([j["hours"] for j in jobs])
        rows.append(
            {
                "strategy": strat,
                "jobs": n_jobs,
                "cost": round(sum(j["cost"] for j in jobs), 2),
                "mean_h": round(float(hours.mean()), 2),
                "p95_h": round(float(np.percentile(hours, 95)), 2),
                "sla_hit_rate": round(float((hours <= cfg.deadline_h + 1e-9).mean()), 4),
                "preemptions": sum(j["preemptions"] for j in jobs),
            }
        )
    base = next((r["cost"] for r in rows if r["strategy"] == "on-demand"), None)
    for r in rows:
        r["savings_vs_od"] = round(1 - r["cost"] / base, 4) if base else None
    return rows


def format_table(rows: list[dict]) -> str:
    head = f"{'strategy':<14}{'cost':>10}{'savings':>9}{'mean_h':>8}{'p95_h':>8}{'SLA hit':>9}{'preempt':>9}"
    lines = [head, "-" * len(head)]
    for r in rows:
        sav = f"{r['savings_vs_od']:.1%}" if r["savings_vs_od"] is not None else "-"
        lines.append(
            f"{r['strategy']:<14}{r['cost']:>10.2f}{sav:>9}{r['mean_h']:>8.2f}"
            f"{r['p95_h']:>8.2f}{r['sla_hit_rate']:>9.1%}{r['preemptions']:>9d}"
        )
    return "\n".join(lines)
