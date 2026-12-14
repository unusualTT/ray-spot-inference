"""Shard scheduler with preemption recovery and deadline-aware fallback."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .checkpoint import CheckpointManager, LocalStore
from .executors import WorkerLost
from .job import JobSpec, shards_for_job
from .preemption import PreemptionInjector


@dataclass
class RunReport:
    backend: str = ""
    shards_total: int = 0
    shards_skipped: int = 0  # already committed by a previous run
    shards_committed: int = 0
    committed_on_spot: int = 0
    committed_on_ondemand: int = 0
    attempts: int = 0
    worker_kills: int = 0
    termination_notices: int = 0
    duplicate_attempts_discarded: int = 0
    deadline_fallback: bool = False
    finished: bool = False
    items_expected: int = 0
    items_in_output: int = 0
    unique_ids_in_output: int = 0
    duplicates_in_output: int = 0
    missing_in_output: int = 0
    wall_time_s: float = 0.0
    deadline_met: bool | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Runner:
    """Schedules shards onto spot / on-demand workers until all are committed.

    * Committed shards (per manifest) are skipped, so re-runs resume.
    * A lost worker's shard is requeued with exponential backoff + jitter.
    * A termination notice drains the worker; its slot is then replaced.
    * If the projected finish time overshoots the deadline, on-demand
      workers are added and previously preempted shards are routed to them.
    """

    def __init__(
        self,
        spec: JobSpec,
        executor,
        spot_workers: int = 4,
        ondemand_workers: int = 0,
        max_ondemand: int = 2,
        injector: PreemptionInjector | None = None,
        notice_s: float = 2.0,
        backoff_base_s: float = 0.05,
        backoff_max_s: float = 1.0,
        deadline_safety: float = 1.25,
        max_attempts: int = 12,
        max_commits: int | None = None,
        on_event: Callable[[dict], None] | None = None,
        seed: int = 0,
    ):
        self.spec, self.ex = spec, executor
        self.n_spot, self.n_od, self.max_od = spot_workers, ondemand_workers, max_ondemand
        self.injector = injector or PreemptionInjector(0.0)
        self.notice_s = notice_s
        self.backoff_base_s, self.backoff_max_s = backoff_base_s, backoff_max_s
        self.deadline_safety = deadline_safety
        self.max_attempts, self.max_commits = max_attempts, max_commits
        self.on_event = on_event or (lambda e: None)
        self.rng = random.Random(seed)
        self.workers: dict[int, str] = {}

    # -- helpers ---------------------------------------------------------
    def _emit(self, kind: str, **kw) -> None:
        self.on_event({"t": round(time.monotonic() - self.t0, 3), "event": kind, **kw})

    def _backoff(self, attempt: int) -> float:
        d = min(self.backoff_max_s, self.backoff_base_s * 2 ** max(0, attempt - 1))
        return d * (0.5 + self.rng.random() / 2)

    def _add_worker(self, pool: str) -> int:
        wid = self.ex.add_worker(pool)
        self.workers[wid] = pool
        return wid

    def _at_risk(self, remaining_items: int, done_items: int) -> bool:
        if self.spec.deadline_s is None or remaining_items == 0:
            return False
        elapsed = time.monotonic() - self.t0
        if done_items:
            rate = done_items / max(elapsed, 1e-6)
        else:
            lat = self.spec.model.get("latency_ms", 0) / 1000.0
            if not lat:
                return False
            rate = len(self.workers) / lat
        return elapsed + self.deadline_safety * remaining_items / rate > self.spec.deadline_s

    def _pick(self, wid: int, pending: dict[int, float], now: float) -> int | None:
        ready = sorted(s for s, t in pending.items() if t <= now)
        if not ready:
            return None
        if self.workers[wid] == "ondemand":
            ready.sort(key=lambda s: -self.ckpt.attempts(s))  # retries first
        elif self.fallback and "ondemand" in self.workers.values():
            ready = [s for s in ready if self.ckpt.attempts(s) == 0]
        return ready[0] if ready else None

    # -- main loop -------------------------------------------------------
    def run(self) -> RunReport:
        self.t0 = time.monotonic()
        self.fallback = False
        spec = self.spec
        self.ckpt = ckpt = CheckpointManager(LocalStore(spec.output_dir))
        ckpt.gc_staging()
        shards = {s.shard_id: s for s in shards_for_job(spec)}
        rep = RunReport(backend=self.ex.name, shards_total=len(shards))
        rep.items_expected = sum(s.size for s in shards.values())

        pending = {sid: 0.0 for sid in shards if not ckpt.is_committed(sid)}
        rep.shards_skipped = len(shards) - len(pending)
        remaining = sum(shards[s].size for s in pending)
        done_items = 0
        for _ in range(self.n_spot):
            self._add_worker("spot")
        for _ in range(self.n_od):
            self._add_worker("ondemand")
        idle = set(self.workers)
        inflight: dict = {}  # handle -> (kind, wid, shard_id)
        self._emit("start", shards=len(shards), pending=len(pending), backend=self.ex.name)

        while pending or any(v[0] == "shard" for v in inflight.values()):
            now = time.monotonic()
            if not self.fallback and self._at_risk(remaining, done_items):
                self.fallback = rep.deadline_fallback = True
                added = 0
                while list(self.workers.values()).count("ondemand") < self.max_od:
                    idle.add(self._add_worker("ondemand"))
                    added += 1
                self._emit("deadline_fallback", ondemand_added=added)

            for wid in sorted(idle):
                sid = self._pick(wid, pending, now)
                if sid is None:
                    continue
                del pending[sid]
                idle.discard(wid)
                attempt = ckpt.record_attempt(sid)
                if attempt > self.max_attempts:
                    raise RuntimeError(f"shard {sid} exceeded {self.max_attempts} attempts")
                rep.attempts += 1
                pool = self.workers[wid]
                fault = self.injector.fault_for(sid, attempt, shards[sid].size, pool)
                h = self.ex.submit(wid, spec, shards[sid], attempt, fault, self.notice_s)
                inflight[h] = ("shard", wid, sid)
                self._emit("dispatch", shard=sid, worker=wid, pool=pool, attempt=attempt)

            if not inflight:
                time.sleep(max(0.0, min(pending.values()) - time.monotonic()) + 1e-3)
                continue

            for h in self.ex.wait(inflight, timeout=0.05):
                kind, wid, sid = inflight.pop(h)
                if kind == "ping":
                    try:
                        if self.ex.is_ready(wid, self.ex.result(h)):
                            idle.add(wid)
                            self._emit("worker_ready", worker=wid)
                        else:
                            inflight[self.ex.ping(wid)] = ("ping", wid, None)
                    except WorkerLost:
                        self.ex.respawn(wid)
                        inflight[self.ex.ping(wid)] = ("ping", wid, None)
                    continue
                try:
                    res = self.ex.result(h)
                except WorkerLost as e:
                    rep.worker_kills += 1
                    ckpt.mark(sid, "preempted")
                    pending[sid] = time.monotonic() + self._backoff(ckpt.attempts(sid))
                    inflight[self.ex.ping(wid)] = ("ping", wid, None)
                    self._emit("worker_lost", shard=sid, worker=wid, error=str(e)[:80])
                    continue
                if res["status"] == "aborted":
                    ckpt.mark(sid, "preempted")
                    pending[sid] = time.monotonic()  # clean handoff, no backoff
                else:
                    if ckpt.commit(sid, res["staged"], res["sha256"], res["items"]):
                        rep.shards_committed += 1
                        pool = self.workers[wid]
                        setattr(rep, f"committed_on_{pool}", getattr(rep, f"committed_on_{pool}") + 1)
                        remaining -= res["items"]
                        done_items += res["items"]
                        self._emit("committed", shard=sid, worker=wid, items=res["items"])
                    else:
                        rep.duplicate_attempts_discarded += 1
                if res["reclaim"]:
                    rep.termination_notices += 1
                    self._emit("notice_drained", shard=sid, worker=wid, outcome=res["status"])
                    self.ex.kill_worker(wid)  # instance goes away; slot is replaced
                    inflight[self.ex.ping(wid)] = ("ping", wid, None)
                else:
                    idle.add(wid)
                if self.max_commits is not None and rep.shards_committed >= self.max_commits:
                    rep.wall_time_s = round(time.monotonic() - self.t0, 3)
                    self._emit("stopped_early", committed=rep.shards_committed)
                    return rep

        ckpt.finalize(list(shards))
        self._verify(rep)
        rep.finished = True
        rep.wall_time_s = round(time.monotonic() - self.t0, 3)
        if spec.deadline_s is not None:
            rep.deadline_met = rep.wall_time_s <= spec.deadline_s
        self._emit("done", wall_time_s=rep.wall_time_s)
        return rep

    def _verify(self, rep: RunReport) -> None:
        ids = []
        with open(f"{self.spec.output_dir}/predictions.jsonl", encoding="utf-8") as f:
            ids = [json.loads(line)["id"] for line in f]
        rep.items_in_output = len(ids)
        rep.unique_ids_in_output = len(set(ids))
        rep.duplicates_in_output = len(ids) - len(set(ids))
        rep.missing_in_output = rep.items_expected - len(set(ids))
