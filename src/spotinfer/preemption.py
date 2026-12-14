"""Preemption injection and termination-notice handling.

Two kinds of preemption are modelled, both only on spot capacity:

* ``kill``   -- the worker process dies abruptly mid-shard (node loss). On the
  Ray backend this is a real ``os._exit`` inside the actor process.
* ``notice`` -- a cloud-style termination notice (AWS sends a 2-minute
  warning; GCP ~30 s). The worker drains: it finishes the in-flight shard
  if the remaining work fits inside the notice window, otherwise it stops
  early and hands the shard back for rescheduling. Either way it exits.

Faults are derived from ``(seed, shard_id, attempt)`` so a given seed injects
the same faults regardless of scheduling order.
"""

from __future__ import annotations

import random
import signal
import time
from dataclasses import dataclass

CLOUD_NOTICE_S = 120.0  # AWS EC2 spot interruption notice


@dataclass(frozen=True)
class Fault:
    kind: str  # "kill" | "notice"
    at_item: int  # index within the shard at which the fault fires


class PreemptionInjector:
    """Decides, per spot shard attempt, whether and how it is preempted.

    ``rate`` is the probability that a single spot shard attempt is
    preempted. ``scripted`` maps ``(shard_id, attempt)`` to a Fault and takes
    precedence over the random draw.
    """

    def __init__(
        self,
        rate: float = 0.0,
        seed: int = 0,
        notice_fraction: float = 0.3,
        scripted: dict[tuple[int, int], Fault] | None = None,
    ):
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        self.rate, self.seed, self.notice_fraction = rate, seed, notice_fraction
        self.scripted = scripted or {}

    def fault_for(self, shard_id: int, attempt: int, size: int, pool: str) -> Fault | None:
        if pool != "spot" or size <= 0:
            return None
        if (shard_id, attempt) in self.scripted:
            return self.scripted[(shard_id, attempt)]
        rng = random.Random(f"{self.seed}:{shard_id}:{attempt}")
        if rng.random() >= self.rate:
            return None
        kind = "notice" if rng.random() < self.notice_fraction else "kill"
        return Fault(kind, rng.randrange(size))


class TerminationNotice:
    """Tracks a pending termination notice and decides how to drain."""

    def __init__(self, window_s: float = CLOUD_NOTICE_S, safety: float = 0.8):
        self.window_s, self.safety = window_s, safety
        self.received_at: float | None = None

    def trigger(self) -> None:
        if self.received_at is None:
            self.received_at = time.monotonic()

    @property
    def pending(self) -> bool:
        return self.received_at is not None

    def time_left(self) -> float:
        if self.received_at is None:
            return float("inf")
        return self.window_s - (time.monotonic() - self.received_at)

    def can_finish(self, remaining_items: int, per_item_s: float) -> bool:
        """True if the in-flight shard can complete before the instance dies."""
        return remaining_items * per_item_s <= self.safety * self.time_left()

    def install_sigterm_handler(self) -> None:
        """Treat SIGTERM as the notice (must be called from the main thread)."""
        signal.signal(signal.SIGTERM, lambda *_: self.trigger())
