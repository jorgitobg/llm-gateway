"""Closed / open / half-open circuit breaker for one provider (ADR 0006).

No method awaits, so on one event loop each call is atomic. Not thread-safe.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

BreakerState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True, slots=True)
class Permit:
    """Leave to call the provider. Settle it with ``success`` or ``failure``; always ``release``."""

    probe: bool
    epoch: int


class CircuitBreaker:
    def __init__(self, *, threshold: int, cooldown_s: float, clock: Callable[[], float]) -> None:
        self._threshold = threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until: float | None = None  # None means closed
        self._probing = False
        # Bumped on every trip and close, so calls admitted before it can no longer decide.
        self._epoch = 0

    @property
    def state(self) -> BreakerState:
        if self._open_until is None:
            return "closed"
        return "open" if self._open_until > self._clock() else "half_open"

    def acquire(self) -> Permit | None:
        """Return a permit, or None when the provider must be skipped."""
        state = self.state
        if state == "closed":
            return Permit(probe=False, epoch=self._epoch)
        if state == "open" or self._probing:
            return None
        self._probing = True
        return Permit(probe=True, epoch=self._epoch)

    def success(self, permit: Permit) -> None:
        if permit.epoch != self._epoch:
            return
        self._failures = 0
        if permit.probe:
            self._open_until = None
            self._probing = False
            self._epoch += 1

    def failure(self, permit: Permit) -> None:
        if permit.epoch != self._epoch:
            return
        self._failures += 1
        if permit.probe or self._failures >= self._threshold:
            self._open_until = self._clock() + self._cooldown_s
            self._failures = 0
            self._probing = False
            self._epoch += 1

    def release(self, permit: Permit) -> None:
        """Free the probe slot if the probe ended without a verdict. Safe to call always."""
        if permit.epoch == self._epoch:  # only the probe can hold the slot here
            self._probing = False
