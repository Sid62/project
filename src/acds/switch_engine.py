"""ACDS dual-threshold hysteresis switching engine (Eqs 20-22)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence


def compute_rule_decision(
    mode: int,
    cqi_history: Sequence[float] | deque[float],
    theta_down: float,
    theta_up: float,
    persistence_window: int,
    min_dwell_steps: int,
    last_switch_step: int,
    use_hysteresis: bool,
    current_step: int,
) -> tuple[int, bool]:
    """Pure ACDS rule evaluation returning (rule_mode, guards_ok)."""
    n = persistence_window
    if len(cqi_history) < n:
        return mode, False

    if (current_step - last_switch_step) < min_dwell_steps:
        return mode, False

    recent = list(cqi_history)[-n:]
    new_mode = mode

    if mode == 0:
        threshold = theta_down if use_hysteresis else (theta_down + theta_up) / 2
        if all(c < threshold for c in recent):
            new_mode = 1
    elif mode == 1:
        threshold = theta_up if use_hysteresis else (theta_down + theta_up) / 2
        if all(c > threshold for c in recent):
            new_mode = 0

    return new_mode, True


@dataclass
class ACDSSwitchEngine:
    """Architecture Control and Decision Switching with hysteresis."""

    theta_down: float = 0.50
    theta_up: float = 0.75
    persistence_window: int = 5
    min_dwell_steps: int = 5
    last_switch_step: int = -10
    use_hysteresis: bool = True
    mode: int = 0
    cqi_history: deque = field(default_factory=lambda: deque(maxlen=20))
    switch_count: int = 0

    @classmethod
    def from_config(cls, thresholds: dict[str, Any], use_hysteresis: bool = True) -> ACDSSwitchEngine:
        acds = thresholds.get("acds", {})
        crossover = acds.get("cqi_crossover", 0.625)
        delta = acds.get("delta", 0.125)
        return cls(
            theta_down=crossover - delta,
            theta_up=crossover + delta,
            persistence_window=acds.get("persistence_window", 5),
            min_dwell_steps=acds.get("min_dwell_steps", 5),
            use_hysteresis=use_hysteresis,
        )

    def record_cqi(self, cqi: float) -> None:
        self.cqi_history.append(cqi)

    def propose(self, cqi: float, step: int = 0) -> tuple[int, bool]:
        """Record CQI sample and compute rule proposal without mutating mode/counters."""
        self.record_cqi(cqi)
        return compute_rule_decision(
            mode=self.mode,
            cqi_history=self.cqi_history,
            theta_down=self.theta_down,
            theta_up=self.theta_up,
            persistence_window=self.persistence_window,
            min_dwell_steps=self.min_dwell_steps,
            last_switch_step=self.last_switch_step,
            use_hysteresis=self.use_hysteresis,
            current_step=step,
        )

    def commit(self, new_mode: int, step: int = 0) -> int:
        """Apply a chosen mode, updating switch_count and last_switch_step if changed."""
        if new_mode != self.mode:
            self.switch_count += 1
            self.mode = new_mode
            self.last_switch_step = step
        return self.mode

    def evaluate(self, cqi: float, current_step: int = 0) -> int:
        """Eq 20: mode switching with dual-threshold hysteresis and dwell time."""
        new_mode, _ = self.propose(cqi, current_step)
        return self.commit(new_mode, current_step)


    def switch_count_metric(self) -> int:
        """Eq 22: SC."""
        return self.switch_count

    @property
    def is_centralized(self) -> bool:
        return self.mode == 0

    @property
    def is_decentralized(self) -> bool:
        return self.mode == 1
