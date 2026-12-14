"""PPO-ACDS Actor-Critic network, RunningNorm, and checkpoint serialization.

`torch` is imported lazily so the rest of the codebase runs without torch installed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.rl.ppo_acds.features import FEATURE_VERSION, OBS_DIM


def compute_thresholds_hash(thresholds: dict[str, Any]) -> str:
    """Stable hash of ACDS / C1 threshold settings for checkpoint compatibility."""
    relevant = {
        "acds": thresholds.get("acds", {}),
        "C1": thresholds.get("C1", 50.0),
    }
    payload = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class RunningNorm:
    """Welford running mean/variance normalizer (frozen at inference)."""

    dim: int = OBS_DIM
    mean: np.ndarray = field(init=False)
    var: np.ndarray = field(init=False)
    count: float = 1e-4

    def __post_init__(self) -> None:
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.var = np.ones(self.dim, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] == 0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-8)
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        mean = self.mean.astype(np.float32)
        std = np.sqrt(self.var.astype(np.float32) + 1e-8)
        normed = (arr - mean) / std
        if clip > 0:
            normed = np.clip(normed, -clip, clip)
        return normed.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "mean": [float(v) for v in self.mean],
            "var": [float(v) for v in self.var],
            "count": float(self.count),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> RunningNorm:
        dim = int(data["dim"])
        rn = cls(dim=dim)
        rn.mean = np.asarray(data["mean"], dtype=np.float64)
        rn.var = np.asarray(data["var"], dtype=np.float64)
        rn.count = float(data["count"])
        return rn


def build_actor_critic(obs_dim: int = OBS_DIM, hidden_dim: int = 64, action_dim: int = 2) -> Any:
    """Build 2x64 tanh ActorCritic with separate heads and orthogonal init."""
    import torch
    import torch.nn as nn

    def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            tanh_gain = math.sqrt(2.0)
            self.actor = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_dim), tanh_gain),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, hidden_dim), tanh_gain),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, action_dim), 0.01),
            )
            self.critic = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_dim), tanh_gain),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, hidden_dim), tanh_gain),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_dim, 1), 1.0),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits = self.actor(x)
            value = self.critic(x).squeeze(-1)
            return logits, value

        def get_logits(self, x: torch.Tensor) -> torch.Tensor:
            return self.actor(x)

        def get_value(self, x: torch.Tensor) -> torch.Tensor:
            return self.critic(x).squeeze(-1)

        def act_stochastic(
            self, x: torch.Tensor, generator: torch.Generator
        ) -> tuple[int, float, float, float]:
            """Sample action using a private torch.Generator (no global RNG)."""
            with torch.no_grad():
                logits, value = self.forward(x)
                log_probs = torch.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)
                action_t = torch.multinomial(probs.squeeze(0), num_samples=1, generator=generator)
                action = int(action_t.item())
                lp = float(log_probs[0, action].item())
                val = float(value.item())
                ent = float(-(probs * log_probs).sum(dim=-1).item())
                return action, lp, val, ent

        def evaluate_actions(
            self, obs: torch.Tensor, actions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            logits, values = self.forward(obs)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            action_log_probs = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
            entropy = -(probs * log_probs).sum(dim=-1)
            return action_log_probs, values, entropy, log_probs

    return ActorCritic()


def meta_path_for(pt_path: Path | str) -> Path:
    p = Path(pt_path)
    return p.with_suffix(".meta.json")


def save_checkpoint(
    pt_path: Path | str,
    model: Any,
    norm: RunningNorm,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save `.pt` weights and `.meta.json` sidecar atomically after verifying loadability."""
    import os
    import torch

    pt = Path(pt_path)
    pt.parent.mkdir(parents=True, exist_ok=True)
    meta_p = meta_path_for(pt)

    full_meta = dict(metadata)
    full_meta["feature_version"] = FEATURE_VERSION
    full_meta["obs_dim"] = OBS_DIM
    full_meta["obs_norm"] = norm.state_dict()
    full_meta.setdefault("promoted", False)

    payload = {
        "model_state_dict": model.state_dict(),
        "obs_norm": norm.state_dict(),
        "feature_version": FEATURE_VERSION,
        "obs_dim": OBS_DIM,
        "hidden_dim": int(full_meta.get("hidden_dim", 64)),
    }

    tmp_pt = pt.with_name(f".{pt.name}.tmp.{os.getpid()}")
    tmp_meta = meta_p.with_name(f".{meta_p.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_pt)
        verified = torch.load(tmp_pt, map_location="cpu", weights_only=False)
        if not isinstance(verified, dict) or "model_state_dict" not in verified:
            raise RuntimeError(f"Saved checkpoint payload verification failed: {tmp_pt}")
        meta_json = json.dumps(full_meta, indent=2)
        tmp_meta.write_text(meta_json, encoding="utf-8")
        json.loads(tmp_meta.read_text(encoding="utf-8"))

        os.replace(tmp_pt, pt)
        os.replace(tmp_meta, meta_p)
    except Exception:
        for p in (tmp_pt, tmp_meta):
            if p.exists():
                p.unlink(missing_ok=True)
        raise
    return pt, meta_p


def load_checkpoint(
    pt_path: Path | str,
    *,
    allow_unpromoted: bool = False,
    expected_thresholds_hash: str | None = None,
) -> tuple[Any, RunningNorm, dict[str, Any]]:
    """Validate metadata & promotion flag, then load model and RunningNorm."""
    import torch

    pt = Path(pt_path)
    meta_p = meta_path_for(pt)
    if not pt.exists():
        raise FileNotFoundError(f"PPO checkpoint not found: {pt}")
    if not meta_p.exists():
        raise FileNotFoundError(f"PPO checkpoint metadata not found: {meta_p}")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if int(meta.get("feature_version", -1)) != FEATURE_VERSION:
        raise ValueError(
            f"Feature version mismatch: checkpoint={meta.get('feature_version')}, expected={FEATURE_VERSION}"
        )
    if int(meta.get("obs_dim", -1)) != OBS_DIM:
        raise ValueError(
            f"Observation dim mismatch: checkpoint={meta.get('obs_dim')}, expected={OBS_DIM}"
        )
    if expected_thresholds_hash is not None and meta.get("thresholds_hash") is not None:
        if meta["thresholds_hash"] != expected_thresholds_hash:
            raise ValueError(
                f"Thresholds hash mismatch: checkpoint={meta['thresholds_hash']}, expected={expected_thresholds_hash}"
            )
    if not allow_unpromoted and not bool(meta.get("promoted", False)):
        raise PermissionError(
            f"Checkpoint {pt} is not promoted (promoted=false). Pass allow_unpromoted=True or DACA_PPO_ALLOW_UNPROMOTED=1 to override."
        )

    payload = torch.load(pt, map_location="cpu", weights_only=False)
    if int(payload.get("feature_version", FEATURE_VERSION)) != FEATURE_VERSION:
        raise ValueError("Payload feature_version mismatch")

    hidden_dim = int(payload.get("hidden_dim", meta.get("hidden_dim", 64)))
    model = build_actor_critic(obs_dim=OBS_DIM, hidden_dim=hidden_dim, action_dim=2)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    norm_dict = meta.get("obs_norm") or payload.get("obs_norm")
    if norm_dict is None:
        raise ValueError("Missing obs_norm in checkpoint")
    norm = RunningNorm.from_state_dict(norm_dict)
    return model, norm, meta
