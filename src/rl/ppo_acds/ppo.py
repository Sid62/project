"""PPO-Clip update with KL-to-reference penalty against BC warm-start."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.rl.ppo_acds.buffer import RolloutBatch
from src.rl.ppo_acds.policy import RunningNorm


@dataclass
class PPOHyperparams:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    entropy_coef_start: float = 0.01
    entropy_coef_end: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.02
    kl_ref_coef: float = 0.05
    hidden_dim: int = 64

    @classmethod
    def from_thresholds(cls, thresholds: dict[str, Any]) -> PPOHyperparams:
        a = thresholds.get("ppo", {}).get("algo", {})
        return cls(
            gamma=float(a.get("gamma", 0.99)),
            gae_lambda=float(a.get("gae_lambda", 0.95)),
            clip_eps=float(a.get("clip_eps", 0.2)),
            lr=float(a.get("lr", 3e-4)),
            entropy_coef_start=float(a.get("entropy_coef_start", 0.01)),
            entropy_coef_end=float(a.get("entropy_coef_end", 0.0)),
            value_coef=float(a.get("value_coef", 0.5)),
            max_grad_norm=float(a.get("max_grad_norm", 0.5)),
            epochs=int(a.get("epochs", 4)),
            minibatch_size=int(a.get("minibatch_size", 256)),
            target_kl=float(a.get("target_kl", 0.02)),
            kl_ref_coef=float(a.get("kl_ref_coef", 0.05)),
            hidden_dim=int(a.get("hidden_dim", 64)),
        )


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y <= 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def ppo_update(
    *,
    model: Any,
    ref_model: Any | None,
    optimizer: Any,
    batch: RolloutBatch,
    norm: RunningNorm,
    ref_norm: RunningNorm | None,
    hp: PPOHyperparams,
    entropy_coef: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Run PPO-Clip update epochs on RolloutBatch using a private numpy RNG."""
    import torch
    import torch.nn as nn

    model.train()
    if ref_model is not None:
        ref_model.eval()

    effective_lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0
    if effective_lr <= 0.0:
        print(
            f"[PPO-UPDATE][WARN] effective_lr={effective_lr:.6g} <= 0.0; "
            "optimizer steps will not update model parameters."
        )
    pre_params = [p.detach().clone() for p in model.parameters()]

    n_total = len(batch.obs)
    obs_norm = norm.normalize(batch.obs)
    obs_t = torch.from_numpy(obs_norm)
    if ref_model is not None:
        rn = ref_norm if ref_norm is not None else norm
        ref_obs_t = torch.from_numpy(rn.normalize(batch.obs))
        with torch.no_grad():
            ref_logits = ref_model.get_logits(ref_obs_t)
            ref_log_probs_all = torch.log_softmax(ref_logits, dim=-1)
    else:
        ref_log_probs_all = None

    actions_t = torch.from_numpy(batch.actions)
    old_lp_t = torch.from_numpy(batch.old_log_probs)
    returns_t = torch.from_numpy(batch.returns)
    mask_t = torch.from_numpy(batch.ppo_mask)

    # Normalize advantages over PPO-zone steps
    adv = batch.advantages.copy()
    if int(batch.ppo_mask.sum()) >= 2:
        m = batch.ppo_mask
        adv_mean = float(np.mean(adv[m]))
        adv_std = float(np.std(adv[m]))
        adv[m] = (adv[m] - adv_mean) / (adv_std + 1e-8)
    adv_t = torch.from_numpy(adv)

    mb_size = min(hp.minibatch_size, n_total)
    pg_losses, v_losses, entropies, kls, kl_refs, clip_fracs = [], [], [], [], [], []
    early_stopped = False

    for _epoch in range(hp.epochs):
        indices = rng.permutation(n_total)
        epoch_kls = []
        for start in range(0, n_total, mb_size):
            mb_idx = indices[start : start + mb_size]
            mb_idx_t = torch.from_numpy(mb_idx.astype(np.int64))

            mb_obs = obs_t[mb_idx_t]
            mb_act = actions_t[mb_idx_t]
            mb_old_lp = old_lp_t[mb_idx_t]
            mb_adv = adv_t[mb_idx_t]
            mb_ret = returns_t[mb_idx_t]
            mb_mask = mask_t[mb_idx_t]

            new_lp, new_val, ent, log_probs_all = model.evaluate_actions(mb_obs, mb_act)
            v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()

            if int(mb_mask.sum().item()) > 0:
                log_ratio = new_lp[mb_mask] - mb_old_lp[mb_mask]
                ratio = torch.exp(log_ratio)
                pg_1 = -mb_adv[mb_mask] * ratio
                pg_2 = -mb_adv[mb_mask] * torch.clamp(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps)
                pg_loss = torch.max(pg_1, pg_2).mean()
                ent_loss = ent[mb_mask].mean()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > hp.clip_eps).float().mean().item())
                epoch_kls.append(approx_kl)
                clip_fracs.append(clip_frac)
                kls.append(approx_kl)

                if ref_log_probs_all is not None and hp.kl_ref_coef > 0.0:
                    mb_ref_lp = ref_log_probs_all[mb_idx_t][mb_mask]
                    mb_cur_lp = log_probs_all[mb_mask]
                    mb_cur_p = torch.exp(mb_cur_lp)
                    kl_ref = (mb_cur_p * (mb_cur_lp - mb_ref_lp)).sum(dim=-1).mean()
                    kl_refs.append(float(kl_ref.item()))
                else:
                    kl_ref = torch.tensor(0.0)
            else:
                pg_loss = torch.tensor(0.0)
                ent_loss = torch.tensor(0.0)
                kl_ref = torch.tensor(0.0)

            loss = (
                pg_loss
                + hp.value_coef * v_loss
                - entropy_coef * ent_loss
                + hp.kl_ref_coef * kl_ref
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
            optimizer.step()

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            entropies.append(float(ent_loss.item()))

        if epoch_kls and float(np.mean(epoch_kls)) > hp.target_kl:
            early_stopped = True
            break

    model.eval()
    with torch.no_grad():
        val_pred = model.get_value(obs_t).numpy()
    ev = explained_variance(val_pred, batch.returns)
    param_sq_delta = 0.0
    for p, pre_p in zip(model.parameters(), pre_params):
        diff = p.detach() - pre_p
        param_sq_delta += float((diff * diff).sum().item())
    param_update_norm = float(math.sqrt(param_sq_delta))

    return {
        "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "kl_ref": float(np.mean(kl_refs)) if kl_refs else 0.0,
        "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "explained_variance": ev,
        "early_stopped": 1.0 if early_stopped else 0.0,
        "effective_lr": effective_lr,
        "param_update_norm": param_update_norm,
        "weights_changed": 1.0 if param_update_norm > 0.0 else 0.0,
    }
