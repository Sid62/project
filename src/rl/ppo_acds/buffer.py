"""Rollout buffer and Generalized Advantage Estimation (GAE) for PPO-ACDS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def compute_gae(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    dones: Sequence[bool] | np.ndarray,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-episode GAE advantages and value targets (returns)."""
    rew = np.asarray(rewards, dtype=np.float32)
    val = np.asarray(values, dtype=np.float32)
    done = np.asarray(dones, dtype=bool)
    t_len = len(rew)
    advantages = np.zeros(t_len, dtype=np.float32)

    last_gae = 0.0
    for t in range(t_len - 1, -1, -1):
        next_non_terminal = 0.0 if done[t] else 1.0
        next_val = float(last_value) if t == t_len - 1 else float(val[t + 1])
        delta = float(rew[t]) + gamma * next_val * next_non_terminal - float(val[t])
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = (advantages + val).astype(np.float32)
    return advantages, returns


def compute_mc_returns(
    rewards: Sequence[float] | np.ndarray,
    *,
    gamma: float = 0.99,
) -> np.ndarray:
    """Compute discounted Monte-Carlo returns for an episode trajectory."""
    rew = np.asarray(rewards, dtype=np.float32)
    out = np.zeros(len(rew), dtype=np.float32)
    running = 0.0
    for t in range(len(rew) - 1, -1, -1):
        running = float(rew[t]) + gamma * running
        out[t] = running
    return out


@dataclass
class RolloutBatch:
    obs: np.ndarray            # (N, OBS_DIM)
    actions: np.ndarray        # (N,) int64
    old_log_probs: np.ndarray  # (N,) float32
    values: np.ndarray         # (N,) float32
    advantages: np.ndarray     # (N,) float32
    returns: np.ndarray        # (N,) float32
    ppo_mask: np.ndarray       # (N,) bool

    @classmethod
    def from_episodes(
        cls,
        episodes: list[list[dict[str, Any]]],
        *,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> RolloutBatch:
        obs_list, act_list, lp_list, val_list, adv_list, ret_list, mask_list = (
            [], [], [], [], [], [], []
        )
        for traj in episodes:
            if not traj:
                continue
            rewards = [step["reward"] for step in traj]
            values = [step["value"] for step in traj]
            dones = [step["done"] for step in traj]
            adv, ret = compute_gae(
                rewards, values, dones, gamma=gamma, gae_lambda=gae_lambda, last_value=0.0
            )
            obs_list.append(np.stack([step["obs"] for step in traj], axis=0))
            act_list.append(np.array([step["action"] for step in traj], dtype=np.int64))
            lp_list.append(np.array([step["log_prob"] for step in traj], dtype=np.float32))
            val_list.append(np.array(values, dtype=np.float32))
            adv_list.append(adv)
            ret_list.append(ret)
            mask_list.append(np.array([step["in_ppo_zone"] for step in traj], dtype=bool))

        return cls(
            obs=np.concatenate(obs_list, axis=0).astype(np.float32),
            actions=np.concatenate(act_list, axis=0).astype(np.int64),
            old_log_probs=np.concatenate(lp_list, axis=0).astype(np.float32),
            values=np.concatenate(val_list, axis=0).astype(np.float32),
            advantages=np.concatenate(adv_list, axis=0).astype(np.float32),
            returns=np.concatenate(ret_list, axis=0).astype(np.float32),
            ppo_mask=np.concatenate(mask_list, axis=0).astype(bool),
        )
