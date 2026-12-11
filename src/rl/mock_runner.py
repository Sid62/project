"""Reusable isolated mock-episode runner for PPO-ACDS training & evaluation."""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path
from typing import Any

from src.coordination.orchestrator import CONFIGS, DACAConfig, DACAOrchestrator
from src.rl.ppo_acds.controller import PPOModeController


def run_mock_episode(
    *,
    config_name: str = "A5",
    scenario: str = "logistics",
    seed: int = 1,
    network_profile: str = "oscillatory",
    max_steps: int = 200,
    controller: PPOModeController | None = None,
    quiet: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one isolated mock episode with temp cache and experience store."""
    cfg: DACAConfig = CONFIGS[config_name]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        kwargs: dict[str, Any] = {
            "scenario": scenario,
            "network_profile": network_profile,
            "seed": seed,
            "config": cfg,
            "max_steps": max_steps,
        }
        if thresholds is not None:
            kwargs["thresholds"] = thresholds
        if controller is not None:
            kwargs["mode_controller"] = controller

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                orch = DACAOrchestrator(**kwargs)
        else:
            orch = DACAOrchestrator(**kwargs)

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        orch.cloud_llm.config["use_mock"] = True
        orch.cloud_llm.config["cache_dir"] = str(cache_dir)
        if hasattr(orch, "experience_store") and orch.experience_store is not None:
            orch.experience_store.store_path = str(tmp_path / "exp.json")
            orch.experience_store._entries.clear()
        for dc in orch.device_llms.values():
            dc.config["use_mock"] = True
            dc.config["cache_dir"] = str(cache_dir)

        if controller is not None:
            controller.reset()

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = orch.run()
        else:
            metrics = orch.run()

    raw = metrics.to_dict()
    traj = list(orch.mode_controller.trajectory) if orch.mode_controller is not None else []
    diag = orch.mode_controller.diagnostics() if orch.mode_controller is not None else {}
    return {
        "metrics": raw,
        "trajectory": traj,
        "diagnostics": diag,
    }
