"""Runtime PPO-ACDS mode controller with safety shield, shadow mode, and fallback."""

from __future__ import annotations

import os
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.rl.ppo_acds.features import FEATURE_VERSION, OBS_DIM, build_observation
from src.rl.ppo_acds.shield import (
    action_to_mode,
    evaluate_shield,
    greedy_action_with_tiebreak,
)


@dataclass
class RewardWeights:
    subtask_weight: float = 10.0
    switch_penalty: float = 0.05
    cloud_call_penalty: float = 0.10
    step_penalty: float = 0.002
    completion_bonus: float = 2.0

    @classmethod
    def from_thresholds(cls, thresholds: dict[str, Any]) -> RewardWeights:
        r = thresholds.get("ppo", {}).get("reward", {})
        return cls(
            subtask_weight=float(r.get("subtask_weight", 10.0)),
            switch_penalty=float(r.get("switch_penalty", 0.05)),
            cloud_call_penalty=float(r.get("cloud_call_penalty", 0.10)),
            step_penalty=float(r.get("step_penalty", 0.002)),
            completion_bonus=float(r.get("completion_bonus", 2.0)),
        )


@dataclass
class PPOModeController:
    """Controls ACDS mode decisions using a shielded PPO policy."""

    model: Any = None
    norm: Any = None
    checkpoint_id: str = "none"
    force_margin: float = 0.05
    shadow: bool = False
    reward_weights: RewardWeights = field(default_factory=RewardWeights)
    stochastic_generator: Any = None  # private torch.Generator during PPO training only
    record_transitions: bool = False
    fallback_reason: str | None = None

    # Per-episode mutable state
    _cqi_ema: float | None = None
    _prev_completed: int = 0
    _prev_cloud_calls: int = 0
    _total_decisions: int = 0
    _ppo_zone_decisions: int = 0
    _agreement_count: int = 0
    _override_count: int = 0
    _fallback_count: int = 0
    _hard_guard_violations: int = 0
    _pending_step: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    episode_summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls,
        thresholds: dict[str, Any],
        *,
        shadow: bool = False,
        checkpoint_path: str | Path | None = None,
        allow_unpromoted: bool | None = None,
    ) -> PPOModeController:
        ppo_cfg = thresholds.get("ppo", {})
        acds_ppo = ppo_cfg.get("acds", {})
        force_margin = float(acds_ppo.get("force_margin", 0.05))
        reward_weights = RewardWeights.from_thresholds(thresholds)

        env_ckpt = os.environ.get("DACA_PPO_CHECKPOINT")
        ckpt = Path(checkpoint_path or env_ckpt or acds_ppo.get("checkpoint_path", "checkpoints/ppo/acds_policy.pt"))
        if not ckpt.is_absolute():
            # Resolve relative to repo root if possible
            from src.config import project_root
            ckpt = project_root() / ckpt

        if allow_unpromoted is None:
            env_allow = os.environ.get("DACA_PPO_ALLOW_UNPROMOTED")
            if env_allow is not None:
                allow_unpromoted = env_allow == "1"
            else:
                allow_unpromoted = bool(acds_ppo.get("allow_unpromoted", False))

        model = None
        norm = None
        ckpt_id = "fallback_rule"
        fallback_reason: str | None = None
        try:
            from src.rl.ppo_acds.policy import compute_thresholds_hash, load_checkpoint

            th_hash = compute_thresholds_hash(thresholds)
            model, norm, meta = load_checkpoint(
                ckpt,
                allow_unpromoted=bool(allow_unpromoted),
                expected_thresholds_hash=th_hash,
            )
            attempt = meta.get("training_attempt", "?")
            promoted = bool(meta.get("promoted", False))
            ckpt_id = f"{ckpt.name}:attempt={attempt}:promoted={promoted}"
        except Exception as exc:
            fallback_reason = str(exc)
            warnings.warn(f"PPO-ACDS falling back to rule policy: {exc}", RuntimeWarning, stacklevel=2)

        return cls(
            model=model,
            norm=norm,
            checkpoint_id=ckpt_id,
            force_margin=force_margin,
            shadow=shadow,
            reward_weights=reward_weights,
            fallback_reason=fallback_reason,
        )

    def reset(self) -> None:
        self._cqi_ema = None
        self._prev_completed = 0
        self._prev_cloud_calls = 0
        self._total_decisions = 0
        self._ppo_zone_decisions = 0
        self._agreement_count = 0
        self._override_count = 0
        self._fallback_count = 0
        self._hard_guard_violations = 0
        self._pending_step = None
        self.trajectory.clear()
        self.episode_summary.clear()

    def build_obs(
        self,
        *,
        sys_cqi: float,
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
        if self._cqi_ema is None:
            self._cqi_ema = float(sys_cqi)
        else:
            self._cqi_ema = 0.3 * float(sys_cqi) + 0.7 * self._cqi_ema

        return build_observation(
            sys_cqi=sys_cqi,
            cqi_ema=self._cqi_ema,
            cqi_history=cqi_history,
            avg_packet_loss=avg_packet_loss,
            avg_latency=avg_latency,
            current_mode=current_mode,
            step=step,
            last_switch_step=last_switch_step,
            min_dwell_steps=min_dwell_steps,
            persistence_window=persistence_window,
            switch_count=switch_count,
            subtask_list=subtask_list,
            max_steps=max_steps,
            dist_mat=dist_mat,
            cqi_matrix=cqi_matrix,
            c1_thresh=c1_thresh,
            theta_down=theta_down,
            theta_up=theta_up,
        )

    def decide(
        self,
        *,
        obs: np.ndarray,
        rule_mode: int,
        guards_ok: bool,
        cqi_history: Sequence[float] | deque[float],
        current_mode: int,
        step: int,
        last_switch_step: int,
        min_dwell_steps: int,
        persistence_window: int,
        theta_down: float,
        theta_up: float,
    ) -> int:
        self._total_decisions += 1
        rule_action = 1 if rule_mode != current_mode else 0

        shield = evaluate_shield(
            cqi_history=cqi_history,
            current_mode=current_mode,
            rule_mode=rule_mode,
            guards_ok=guards_ok,
            step=step,
            last_switch_step=last_switch_step,
            min_dwell_steps=min_dwell_steps,
            persistence_window=persistence_window,
            theta_down=theta_down,
            theta_up=theta_up,
            force_margin=self.force_margin,
        )

        ppo_action = rule_action
        ppo_mode = rule_mode
        log_prob = 0.0
        value = 0.0
        did_fallback = False

        if not shield.consult_ppo:
            ppo_mode = int(shield.forced_mode) if shield.forced_mode is not None else rule_mode
            ppo_action = 1 if ppo_mode != current_mode else 0
        else:
            self._ppo_zone_decisions += 1
            if self.model is None or self.norm is None:
                self._fallback_count += 1
                did_fallback = True
                ppo_mode = rule_mode
                ppo_action = rule_action
            else:
                try:
                    if obs.shape != (OBS_DIM,) or not np.all(np.isfinite(obs)):
                        raise ValueError("Invalid observation vector")
                    import torch

                    obs_norm = self.norm.normalize(obs)
                    if not np.all(np.isfinite(obs_norm)):
                        raise ValueError("Non-finite normalized observation")
                    obs_t = torch.from_numpy(obs_norm).unsqueeze(0)

                    if self.stochastic_generator is not None:
                        ppo_action, log_prob, value, _ = self.model.act_stochastic(
                            obs_t, self.stochastic_generator
                        )
                    else:
                        with torch.no_grad():
                            logits, val_t = self.model(obs_t)
                            if not torch.all(torch.isfinite(logits)) or not torch.isfinite(val_t):
                                raise ValueError("Non-finite network output")
                            lk = float(logits[0, 0].item())
                            ls = float(logits[0, 1].item())
                            ppo_action = greedy_action_with_tiebreak(
                                lk, ls, current_mode=current_mode, rule_mode=rule_mode
                            )
                            log_probs = torch.log_softmax(logits, dim=-1)
                            log_prob = float(log_probs[0, ppo_action].item())
                            value = float(val_t.item())
                    ppo_mode = action_to_mode(current_mode, ppo_action)
                except Exception:
                    self._fallback_count += 1
                    did_fallback = True
                    ppo_mode = rule_mode
                    ppo_action = rule_action

        # Agreement tracks whether PPO's proposed decision matches the rule's decision
        if ppo_mode == rule_mode:
            self._agreement_count += 1

        executed_mode = rule_mode if self.shadow else ppo_mode
        if not self.shadow and shield.consult_ppo and not did_fallback and executed_mode != rule_mode:
            self._override_count += 1

        if not guards_ok and executed_mode != current_mode:
            self._hard_guard_violations += 1

        if self.record_transitions:
            self._pending_step = {
                "step": int(step),
                "obs": obs.copy(),
                "action": int(ppo_action),
                "rule_action": int(rule_action),
                "log_prob": float(log_prob),
                "value": float(value),
                "in_ppo_zone": bool(shield.consult_ppo),
                "zone": shield.zone,
                "current_mode": int(current_mode),
                "executed_mode": int(executed_mode),
            }

        return executed_mode

    def on_step_end(
        self,
        *,
        step: int,
        completed_subtasks: int,
        total_subtasks: int,
        switched: bool,
        cloud_api_calls: int,
        max_steps: int,
    ) -> None:
        delta_subtasks = max(0, completed_subtasks - self._prev_completed)
        delta_cloud = max(0, cloud_api_calls - self._prev_cloud_calls)
        self._prev_completed = completed_subtasks
        self._prev_cloud_calls = cloud_api_calls

        w = self.reward_weights
        n_sub = max(1, total_subtasks)
        reward = (
            w.subtask_weight * (float(delta_subtasks) / float(n_sub))
            - (w.switch_penalty if switched else 0.0)
            - w.cloud_call_penalty * float(delta_cloud)
            - w.step_penalty
        )
        done = False
        if (total_subtasks > 0 and completed_subtasks >= total_subtasks) or (step + 1 >= max_steps):
            done = True
            if total_subtasks > 0 and completed_subtasks >= total_subtasks:
                reward += w.completion_bonus * max(0.0, 1.0 - float(step + 1) / float(max(1, max_steps)))

        if self.record_transitions and self._pending_step is not None:
            rec = self._pending_step
            rec["reward"] = float(reward)
            rec["done"] = bool(done)
            self.trajectory.append(rec)
            self._pending_step = None

    def on_episode_end(self, *, success_rate: float, steps: int) -> None:
        self.episode_summary = {
            "success_rate": float(success_rate),
            "steps": int(steps),
            **self.diagnostics(),
        }

    def diagnostics(self) -> dict[str, Any]:
        agree = (
            float(self._agreement_count) / float(self._total_decisions)
            if self._total_decisions > 0
            else 1.0
        )
        return {
            "ppo_agreement_with_rule": round(agree, 6),
            "ppo_override_count": int(self._override_count),
            "ppo_fallback_count": int(self._fallback_count),
            "ppo_checkpoint_id": self.checkpoint_id,
            "ppo_zone_decisions": int(self._ppo_zone_decisions),
            "ppo_total_decisions": int(self._total_decisions),
            "hard_guard_violations": int(self._hard_guard_violations),
        }
