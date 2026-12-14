"""Execution backends: real Ray actors, or a thread-based local fallback.

Both expose the same small interface to the runner:

    add_worker(pool) -> wid        submit(wid, ...) -> handle
    ping(wid) -> handle            wait(handles, timeout) -> ready handles
    result(handle)                 kill_worker(wid) / respawn(wid) / shutdown()

``result`` raises :class:`WorkerLost` when the worker died under the task.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait

from .checkpoint import LocalStore, stage_output
from .job import JobSpec, Shard, read_shard
from .model import load_model
from .preemption import Fault, TerminationNotice

POOLS = ("spot", "ondemand")


class WorkerLost(Exception):
    """The worker (process / node) running a task disappeared."""


def run_shard_attempt(
    spec: JobSpec,
    shard: Shard,
    attempt: int,
    fault: Fault | None,
    notice_s: float,
    hard_exit: bool,
    model=None,
) -> dict:
    """Process one shard attempt and stage its output. Runs on the worker."""
    model = model or load_model(**spec.model)
    records = read_shard(spec.input_path, shard)
    notice = TerminationNotice(window_s=notice_s)
    reclaim = False
    out: list[str] = []
    t0 = time.monotonic()
    for i, rec in enumerate(records):
        if fault is not None and i == fault.at_item:
            if fault.kind == "kill":
                if hard_exit:
                    os._exit(1)  # abrupt process death, as on node loss
                raise WorkerLost(f"injected kill on shard {shard.shard_id}")
            notice.trigger()
            reclaim = True
            per_item = (time.monotonic() - t0) / i if i else model.latency_s
            if not notice.can_finish(len(records) - i, per_item):
                return {"status": "aborted", "items_done": i, "reclaim": True}
        out.append(json.dumps(model.predict(rec), sort_keys=True))
    key, digest = stage_output(LocalStore(spec.output_dir), shard.shard_id, attempt, out)
    return {
        "status": "drained" if reclaim else "ok",
        "staged": key,
        "sha256": digest,
        "items": len(out),
        "reclaim": reclaim,
    }


class LocalExecutor:
    """Threads in one process. Kills are simulated by raising WorkerLost."""

    name = "local"

    def __init__(self, restart_delay_s: float = 0.05):
        self.pool = ThreadPoolExecutor(max_workers=64)
        self.workers: dict[int, str] = {}
        self.restart_delay_s = restart_delay_s

    def add_worker(self, pool: str) -> int:
        wid = len(self.workers)
        self.workers[wid] = pool
        return wid

    def submit(self, wid, spec, shard, attempt, fault, notice_s) -> Future:
        return self.pool.submit(run_shard_attempt, spec, shard, attempt, fault, notice_s, False)

    def ping(self, wid) -> Future:
        return self.pool.submit(time.sleep, self.restart_delay_s)

    def wait(self, handles, timeout: float):
        done, _ = futures_wait(list(handles), timeout=timeout, return_when=FIRST_COMPLETED)
        return list(done)

    def result(self, handle):
        return handle.result()

    def is_ready(self, wid, ping_value) -> bool:
        return True

    def kill_worker(self, wid) -> None:
        pass  # threads cannot be killed; the replacement is implicit

    def respawn(self, wid) -> None:
        pass

    def shutdown(self, stop_ray: bool = False) -> None:
        self.pool.shutdown(wait=True)


def ray_available() -> bool:
    try:
        import ray  # noqa: F401
    except ImportError:
        return False
    return True


class RayExecutor:
    """One Ray actor per worker slot, pinned to a pool via custom resources.

    The local node advertises ``spot`` and ``ondemand`` resources; on a real
    cluster these would be set per node group (``ray start --resources``).
    Actors use ``max_restarts`` so Ray replaces a dead worker process, and
    ``max_task_retries=0`` so the *runner* sees the failure and can reschedule
    the shard elsewhere (e.g. on on-demand capacity) instead of Ray blindly
    retrying on the same spot slot.
    """

    name = "ray"
    MAX_RESTARTS = 8

    def __init__(self, num_cpus: int | None = None):
        import ray

        self.ray = ray
        if not ray.is_initialized():
            ray.init(
                num_cpus=num_cpus,
                resources={"spot": 1000, "ondemand": 1000},
                include_dashboard=False,
                log_to_driver=False,
                configure_logging=False,
            )

        @ray.remote(num_cpus=0, max_restarts=self.MAX_RESTARTS, max_task_retries=0)
        class ShardWorker:
            def __init__(self, pool: str):
                self.pool = pool
                self.model = None

            def ping(self) -> int:
                return os.getpid()

            def run(self, spec, shard, attempt, fault, notice_s):
                if self.model is None:
                    self.model = load_model(**spec.model)
                return run_shard_attempt(spec, shard, attempt, fault, notice_s, True, model=self.model)

        self._cls = ShardWorker
        self.workers: dict[int, str] = {}
        self.actors: dict[int, object] = {}
        self.stale_pid: dict[int, int] = {}

    def _create(self, wid: int) -> None:
        pool = self.workers[wid]
        self.actors[wid] = self._cls.options(resources={pool: 1}).remote(pool)

    def add_worker(self, pool: str) -> int:
        wid = len(self.workers)
        self.workers[wid] = pool
        self._create(wid)
        return wid

    def submit(self, wid, spec, shard, attempt, fault, notice_s):
        return self.actors[wid].run.remote(spec, shard, attempt, fault, notice_s)

    def ping(self, wid):
        return self.actors[wid].ping.remote()

    def wait(self, handles, timeout: float):
        refs = list(handles)
        ready, rest = self.ray.wait(refs, num_returns=1, timeout=timeout)
        if ready and rest:
            more, _ = self.ray.wait(rest, num_returns=len(rest), timeout=0)
            ready += more
        return ready

    def result(self, handle):
        try:
            return self.ray.get(handle)
        except self.ray.exceptions.RayActorError as e:
            raise WorkerLost(str(e).splitlines()[0]) from e

    def is_ready(self, wid, ping_value) -> bool:
        """A reclaimed worker is ready only once a *new* process answers."""
        return ping_value != self.stale_pid.get(wid)

    def kill_worker(self, wid) -> None:
        """Kill the actor process; Ray restarts it (models a replacement VM)."""
        self.stale_pid[wid] = self.ray.get(self.actors[wid].ping.remote(), timeout=30)
        self.ray.kill(self.actors[wid], no_restart=False)

    def respawn(self, wid) -> None:
        self.ray.kill(self.actors[wid], no_restart=True)
        self._create(wid)

    def shutdown(self, stop_ray: bool = False) -> None:
        for a in self.actors.values():
            self.ray.kill(a, no_restart=True)
        self.actors.clear()
        if stop_ray:
            self.ray.shutdown()


def make_executor(backend: str = "auto"):
    if backend == "auto":
        backend = "ray" if ray_available() else "local"
    if backend == "ray":
        return RayExecutor()
    if backend == "local":
        return LocalExecutor()
    raise ValueError(f"unknown backend {backend!r}")
