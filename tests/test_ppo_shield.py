"""Table-driven unit tests for the PPO-ACDS safety shield (§1.2)."""

from __future__ import annotations

import pytest

from src.rl.ppo_acds.shield import (
    action_to_mode,
    evaluate_shield,
    greedy_action_with_tiebreak,
)


@pytest.mark.parametrize(
    "history,current_mode,rule_mode,guards_ok,step,last_sw,expected_zone,expected_consult,expected_mode",
    [
        # 1. Hard guard: history shorter than persistence_window=4
        ([0.4, 0.4, 0.4], 0, 0, False, 10, -10, "hard_guard", False, 0),
        # 2. Hard guard: within min_dwell_steps=5
        ([0.4, 0.4, 0.4, 0.4], 1, 1, False, 12, 8, "hard_guard", False, 1),
        # 3. Rule-forced zone: mode 0 -> 1, max(w) < 0.61 - 0.05 = 0.56
        ([0.50, 0.52, 0.54, 0.55], 0, 1, True, 20, 0, "rule_forced", False, 1),
        # 4. Rule-forced zone: mode 1 -> 0, min(w) > 0.69 + 0.05 = 0.74
        ([0.75, 0.80, 0.78, 0.76], 1, 0, True, 20, 0, "rule_forced", False, 0),
        # 5. Hold-forced zone: mode 0, min(w) > theta_up (0.69)
        ([0.70, 0.72, 0.75, 0.71], 0, 0, True, 20, 0, "hold_forced", False, 0),
        # 6. Hold-forced zone: mode 1, max(w) < theta_down (0.61)
        ([0.55, 0.58, 0.60, 0.52], 1, 1, True, 20, 0, "hold_forced", False, 1),
        # 7. PPO zone: mode 0, rule proposes switch (max(w)=0.59 >= 0.56)
        ([0.56, 0.58, 0.59, 0.57], 0, 1, True, 20, 0, "ppo_zone", True, None),
        # 8. PPO zone: mode 0, ambiguous CQI inside [0.61, 0.69]
        ([0.62, 0.65, 0.64, 0.66], 0, 0, True, 20, 0, "ppo_zone", True, None),
        # 9. PPO zone: mode 1, rule proposes switch (min(w)=0.70 <= 0.74)
        ([0.70, 0.71, 0.72, 0.73], 1, 0, True, 20, 0, "ppo_zone", True, None),
        # 10. PPO zone: mode 1, window straddles theta_down
        ([0.59, 0.62, 0.63, 0.60], 1, 1, True, 20, 0, "ppo_zone", True, None),
    ],
)
def test_shield_zones(
    history,
    current_mode,
    rule_mode,
    guards_ok,
    step,
    last_sw,
    expected_zone,
    expected_consult,
    expected_mode,
):
    res = evaluate_shield(
        cqi_history=history,
        current_mode=current_mode,
        rule_mode=rule_mode,
        guards_ok=guards_ok,
        step=step,
        last_switch_step=last_sw,
        min_dwell_steps=5,
        persistence_window=4,
        theta_down=0.61,
        theta_up=0.69,
        force_margin=0.05,
    )
    assert res.zone == expected_zone
    assert res.consult_ppo is expected_consult
    assert res.forced_mode == expected_mode


def test_greedy_tiebreak_toward_rule():
    # Exact / near tie -> rule's action
    assert greedy_action_with_tiebreak(1.0, 1.0 + 5e-7, current_mode=0, rule_mode=1) == 1
    assert greedy_action_with_tiebreak(1.0, 1.0 - 5e-7, current_mode=0, rule_mode=0) == 0
    # Clear preference -> argmax
    assert greedy_action_with_tiebreak(2.0, 1.0, current_mode=0, rule_mode=1) == 0
    assert greedy_action_with_tiebreak(1.0, 2.0, current_mode=0, rule_mode=0) == 1
    assert action_to_mode(0, 1) == 1
    assert action_to_mode(1, 1) == 0
    assert action_to_mode(1, 0) == 1
