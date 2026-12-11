"""Safety shield for PPO-ACDS switching decisions (pure Python, no torch)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ShieldResult:
    zone: str  # "hard_guard" | "rule_forced" | "hold_forced" | "ppo_zone"
    consult_ppo: bool
    forced_mode: int | None


def evaluate_shield(
    *,
    cqi_history: Sequence[float] | deque[float],
    current_mode: int,
    rule_mode: int,
    guards_ok: bool,
    step: int,
    last_switch_step: int,
    min_dwell_steps: int,
    persistence_window: int,
    theta_down: float,
    theta_up: float,
    force_margin: float = 0.05,
) -> ShieldResult:
    """Evaluate safety shield before consulting PPO (§1.2)."""
    n = max(1, int(persistence_window))
    if (not guards_ok) or len(cqi_history) < n or (step - last_switch_step) < min_dwell_steps:
        return ShieldResult(zone="hard_guard", consult_ppo=False, forced_mode=current_mode)

    w = list(cqi_history)[-n:]
    w_min = min(w)
    w_max = max(w)

    # Rule-forced zone: rule proposes switch and window is deep inside switching region
    if rule_mode != current_mode:
        if current_mode == 0 and rule_mode == 1 and w_max < (theta_down - force_margin):
            return ShieldResult(zone="rule_forced", consult_ppo=False, forced_mode=rule_mode)
        if current_mode == 1 and rule_mode == 0 and w_min > (theta_up + force_margin):
            return ShieldResult(zone="rule_forced", consult_ppo=False, forced_mode=rule_mode)

    # Hold-forced zone: link is clearly healthy for current mode
    if current_mode == 0 and w_min > theta_up:
        return ShieldResult(zone="hold_forced", consult_ppo=False, forced_mode=current_mode)
    if current_mode == 1 and w_max < theta_down:
        return ShieldResult(zone="hold_forced", consult_ppo=False, forced_mode=current_mode)

    # Ambiguous band -> PPO zone
    return ShieldResult(zone="ppo_zone", consult_ppo=True, forced_mode=None)


def greedy_action_with_tiebreak(
    logit_keep: float,
    logit_switch: float,
    current_mode: int,
    rule_mode: int,
    tie_eps: float = 1e-6,
) -> int:
    """Select greedy action (0=keep, 1=toggle), breaking near-ties toward rule."""
    if abs(logit_keep - logit_switch) < tie_eps:
        return 1 if rule_mode != current_mode else 0
    return 0 if logit_keep > logit_switch else 1


def action_to_mode(current_mode: int, action: int) -> int:
    """Convert discrete action (0=keep, 1=toggle) to target mode (0 or 1)."""
    return (1 - current_mode) if action == 1 else current_mode
