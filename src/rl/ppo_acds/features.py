"""Observation feature extraction for PPO-ACDS (FEATURE_VERSION = 1)."""

from __future__ import annotations

from collections import deque
from typing import Any, Sequence

import numpy as np

FEATURE_VERSION = 1
OBS_DIM = 17


def _cqi_slope(history: Sequence[float] | deque[float], window: int = 5) -> float:
    """OLS slope over up to the last `window` CQI samples, clipped to [-1, 1]."""
    n_avail = len(history)
    if n_avail < 2:
        return 0.0
    k = min(n_avail, window)
    y = np.asarray(list(history)[-k:], dtype=np.float64)
    x = np.arange(k, dtype=np.float64)
    x_mean = x.mean()
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        return 0.0
    slope = float(np.dot(dx, y - y.mean()) / denom)
    return float(np.clip(slope, -1.0, 1.0))


def build_observation(
    *,
    sys_cqi: float,
    cqi_ema: float,
    cqi_history: Sequence[float] | deque[float],
    avg_packet_loss: float,
    avg_latency: float,
    current_mode: int,
    step: int,
    last_switch_step: int,
    min_dwell_steps: int,
    persistence_window: int,
    switch_count: int,
    subtask_list: Sequence[Any],
    max_steps: int,
    dist_mat: np.ndarray,
    cqi_matrix: np.ndarray,
    c1_thresh: float,
    theta_down: float,
    theta_up: float,
) -> np.ndarray:
    """Build fixed-order 17-dim finite float32 observation vector for PPO-ACDS."""
    hist_list = list(cqi_history)
    n_win = max(1, int(persistence_window))
    if hist_list:
        win = hist_list[-n_win:]
        win_min = float(min(win))
        win_max = float(max(win))
        win_mean = float(sum(win) / len(win))
    else:
        win_min = float(sys_cqi)
        win_max = float(sys_cqi)
        win_mean = float(sys_cqi)

    slope = _cqi_slope(hist_list, window=5)

    dwell_denom = max(1.0, 2.0 * float(min_dwell_steps))
    dwell_ratio = min(1.0, max(0.0, float(step - last_switch_step)) / dwell_denom)
    switch_norm = min(1.0, max(0.0, float(switch_count) / 10.0))

    n_subtasks = len(subtask_list)
    if n_subtasks > 0:
        completed = sum(1 for s in subtask_list if getattr(s, "completed", False))
        subtask_frac = float(completed) / float(n_subtasks)
    else:
        subtask_frac = 0.0

    step_frac = float(step) / float(max(1, max_steps))

    n_agents = int(dist_mat.shape[0]) if dist_mat is not None and dist_mat.ndim == 2 else 0
    if n_agents > 1 and cqi_matrix is not None and cqi_matrix.shape == (n_agents, n_agents):
        off_diag = ~np.eye(n_agents, dtype=bool)
        in_range = (dist_mat <= c1_thresh) & off_diag
        total_pairs = float(n_agents * (n_agents - 1))
        in_range_count = int(np.sum(in_range))
        pair_in_range_frac = float(in_range_count) / total_pairs
        pair_cqi_mean = float(np.mean(cqi_matrix[in_range])) if in_range_count > 0 else 0.0
    else:
        pair_cqi_mean = 0.0
        pair_in_range_frac = 0.0

    dist_to_up = float(theta_up - win_mean)
    dist_to_down = float(win_mean - theta_down)

    obs = np.array(
        [
            float(sys_cqi),          # 1. sys_cqi
            float(cqi_ema),          # 2. EMA of CQI (alpha=0.3)
            slope,                   # 3. CQI slope over last 5 samples
            win_min,                 # 4. persistence window min
            win_max,                 # 5. persistence window max
            win_mean,                # 6. persistence window mean
            float(avg_packet_loss),  # 7. avg_packet_loss
            float(avg_latency),      # 8. avg_latency normalized
            float(current_mode),     # 9. current mode (0/1)
            dwell_ratio,             # 10. min(1, steps_since_last_switch / (2*min_dwell_steps))
            switch_norm,             # 11. min(1, switch_count / 10)
            subtask_frac,            # 12. fraction of subtasks completed
            step_frac,               # 13. step / max_steps
            pair_cqi_mean,           # 14. mean pairwise CQI over pairs with dist <= C1
            pair_in_range_frac,      # 15. fraction of agent pairs with dist <= C1
            dist_to_up,              # 16a. theta_up - window_mean
            dist_to_down,            # 16b. window_mean - theta_down
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(obs)):
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    return obs
