"""Tests for ACDS switch_engine refactor equivalence, flag-off identity, and shadow mode."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.acds.switch_engine import ACDSSwitchEngine
from src.coordination.orchestrator import CONFIGS, DACAOrchestrator
from src.rl.mock_runner import run_mock_episode


@pytest.mark.parametrize("use_hysteresis", [True, False])
def test_acds_refactor_equivalence(use_hysteresis: bool):
    """evaluate() and propose()+commit(rule_mode) match over >=1,000 random/oscillating sequences."""
    rng = np.random.Generator(np.random.PCG64(12345))
    for seq_idx in range(1000):
        e1 = ACDSSwitchEngine(
            theta_down=0.61,
            theta_up=0.69,
            persistence_window=4,
            min_dwell_steps=5,
            use_hysteresis=use_hysteresis,
        )
        e2 = ACDSSwitchEngine(
            theta_down=0.61,
            theta_up=0.69,
            persistence_window=4,
            min_dwell_steps=5,
            use_hysteresis=use_hysteresis,
        )
        if seq_idx % 3 == 0:
            # Oscillatory sequence crossing thresholds
            t = np.arange(60, dtype=np.float64)
            cqis = 0.65 + 0.25 * np.sin(2.0 * np.pi * t / 18.0 + (seq_idx % 7))
            cqis = np.clip(cqis + rng.normal(0.0, 0.03, size=60), 0.0, 1.0)
        else:
            cqis = rng.uniform(0.2, 1.0, size=60)

        modes1, modes2 = [], []
        for step, c in enumerate(cqis):
            m1 = e1.evaluate(float(c), step)
            rule_mode, _ = e2.propose(float(c), step)
            m2 = e2.commit(rule_mode, step)
            modes1.append(m1)
            modes2.append(m2)

        assert modes1 == modes2
        assert e1.switch_count == e2.switch_count
        assert e1.last_switch_step == e2.last_switch_step
        assert list(e1.cqi_history) == list(e2.cqi_history)


def test_ppo_flag_off_identity():
    """A5 on 3 (scenario, seed) pairs equals golden_A5_mock.json exactly, with no PPO metadata."""
    golden_path = Path(__file__).resolve().parent.parent / "checkpoints" / "ppo" / "golden_A5_mock.json"
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    tracked = payload["tracked_fields"]
    by_key = {(r["scenario"], r["seed"]): r for r in payload["records"]}

    pairs = [("logistics", 1), ("inspection", 5), ("search_rescue", 10)]
    for scenario, seed in pairs:
        res = run_mock_episode(config_name="A5", scenario=scenario, seed=seed, max_steps=200)
        actual = {k: res["metrics"][k] for k in tracked}
        assert actual == by_key[(scenario, seed)]
        assert "ppo" not in res["metrics"].get("metadata", {})
        assert "ppo" not in CONFIGS["A5"].to_run_config().to_dict()


def test_shadow_mode_identity(monkeypatch, tmp_path):
    """Shadow mode runs PPO inference without changing A5 metrics or global RNG."""
    torch = pytest.importorskip("torch")
    from src.config import get_thresholds
    from src.rl.ppo_acds.policy import (
        RunningNorm,
        build_actor_critic,
        compute_thresholds_hash,
        save_checkpoint,
    )

    th = get_thresholds()
    model = build_actor_critic()
    norm = RunningNorm()
    ckpt_pt = tmp_path / "shadow.pt"
    save_checkpoint(
        ckpt_pt,
        model,
        norm,
        {"thresholds_hash": compute_thresholds_hash(th), "promoted": False, "training_attempt": 0},
    )

    monkeypatch.setenv("DACA_PPO_SHADOW", "1")
    monkeypatch.setenv("DACA_PPO_ALLOW_UNPROMOTED", "1")
    monkeypatch.setenv("DACA_PPO_CHECKPOINT", str(ckpt_pt))

    golden_path = Path(__file__).resolve().parent.parent / "checkpoints" / "ppo" / "golden_A5_mock.json"
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    tracked = payload["tracked_fields"]
    by_key = {(r["scenario"], r["seed"]): r for r in payload["records"]}

    orch = DACAOrchestrator(
        scenario="logistics",
        network_profile="oscillatory",
        seed=1,
        config=CONFIGS["A5"],
        max_steps=200,
    )
    orch.cloud_llm.config["use_mock"] = True
    orch.cloud_llm.config["cache_dir"] = str(tmp_path / "cache")
    orch.experience_store.store_path = str(tmp_path / "exp.json")
    orch.experience_store._entries.clear()
    for dc in orch.device_llms.values():
        dc.config["use_mock"] = True
        dc.config["cache_dir"] = str(tmp_path / "cache")

    assert orch.mode_controller is not None
    assert orch.mode_controller.shadow is True
    assert orch.mode_controller.model is not None

    m = orch.run().to_dict()
    assert {k: m[k] for k in tracked} == by_key[("logistics", 1)]
    diag = orch.mode_controller.diagnostics()
    assert diag["ppo_fallback_count"] == 0
    assert diag["ppo_total_decisions"] == m["steps"]
    assert "ppo" not in m["metadata"]


def test_no_torch_import_on_flag_off(monkeypatch):
    """Default A5 path and shield/orchestrator imports work without torch installed."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    # Even with torch unavailable, A5 runs without error
    res = run_mock_episode(config_name="A5", scenario="logistics", seed=1, max_steps=30)
    assert res["metrics"]["steps"] > 0
    assert "ppo" not in res["metrics"].get("metadata", {})


def test_a6_uses_promoted_checkpoint():
    """CONFIGS['A6'] loads the promoted checkpoint with 0 fallbacks and emits metadata['ppo']."""
    pytest.importorskip("torch")
    ckpt = Path(__file__).resolve().parent.parent / "checkpoints" / "ppo" / "acds_policy.pt"
    if not ckpt.exists():
        pytest.skip("acds_policy.pt not trained yet")

    res = run_mock_episode(config_name="A6", scenario="logistics", seed=1, max_steps=50)
    meta = res["metrics"].get("metadata", {})
    assert "ppo" in meta
    assert meta["ppo"]["ppo_fallback_count"] == 0
    assert meta["ppo"]["hard_guard_violations"] == 0
    assert "promoted=True" in meta["ppo"]["ppo_checkpoint_id"]
