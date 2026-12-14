"""Tests for automatic PPO checkpoint detection, --iterations-per-run, strict config compatibility, and atomic saves."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.llm.cloud_llm_client import CloudLLMClient
from src.llm.device_llm_client import DeviceLLMClient
from tests.test_real_llm_ppo import _fake_cloud_api, _fake_vllm_call


def _base_mock_argv(out_dir: Path, *, iterations: int = 4, per_run: int | None = None, max_steps: int = 40, extra: list[str] | None = None) -> list[str]:
    argv = [
        "train_ppo_acds.py",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "1",
        "--iterations", str(iterations),
        "--episodes-per-iter", "3",
        "--eval-interval", "2",
        "--max-steps", str(max_steps),
        "--lr", "0.0003",
        "--kl-ref-coef", "0.05",
        "--scenarios", "logistics",
        "--out", str(out_dir),
    ]
    if per_run is not None:
        argv.extend(["--iterations-per-run", str(per_run)])
    if extra:
        argv.extend(extra)
    return argv


def test_auto_resume_equivalence_and_skip_bc(monkeypatch, tmp_path, capsys):
    """Split run (2 + 2) via auto-resume matches uninterrupted 4-iter run, skips BC, and halts when complete."""
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    cont_dir = tmp_path / "continuous"
    split_dir = tmp_path / "split"

    # Baseline uninterrupted 4-iteration run
    monkeypatch.setattr(sys, "argv", _base_mock_argv(cont_dir, iterations=4, per_run=None))
    assert train_cli.main() == 0

    # Session 1 of split run: iterations 1..2 (fresh)
    monkeypatch.setattr(sys, "argv", _base_mock_argv(split_dir, iterations=4, per_run=2))
    assert train_cli.main() == 0

    state_1 = torch.load(split_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert state_1["iteration"] == 2
    assert state_1["attempt"] == 1
    assert len(state_1["log_rows"]) == 2
    assert [int(r["iteration"]) for r in state_1["log_rows"]] == [1, 2]

    # Session 2 of split run: auto-resumes WITHOUT --resume-from, must NOT repeat BC or init val, runs 3..4
    with patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC collect repeated!")), \
         patch.object(train_cli, "train_bc", side_effect=AssertionError("BC train repeated!")):
        monkeypatch.setattr(sys, "argv", _base_mock_argv(split_dir, iterations=4, per_run=2))
        assert train_cli.main() == 0

    state_2 = torch.load(split_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    state_c = torch.load(cont_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)

    # Attempt must NOT increment on resume; completed iteration must reach 4
    assert state_2["iteration"] == 4
    assert state_2["attempt"] == 1
    assert [int(r["iteration"]) for r in state_2["log_rows"]] == [1, 2, 3, 4]

    # Compare CSV rows, weights, optimizer state, RNG state, and seeds used vs uninterrupted run
    with open(split_dir / "train_log.csv", encoding="utf-8") as f1, \
         open(cont_dir / "train_log.csv", encoding="utf-8") as f2:
        rows_split = list(csv.DictReader(f1))
        rows_cont = list(csv.DictReader(f2))
    assert len(rows_split) == len(rows_cont) == 4
    for rs, rc in zip(rows_split, rows_cont):
        assert rs["iteration"] == rc["iteration"]
        assert rs["lr"] == rc["lr"]
        for col in rs:
            if rs[col] == "" and rc[col] == "":
                continue
            assert float(rs[col]) == pytest.approx(float(rc[col]), abs=1e-4)
    assert state_2["ppo_train_seeds_used"] == state_c["ppo_train_seeds_used"]
    assert state_2["sample_rng_state"] == state_c["sample_rng_state"]
    assert state_2["update_rng_state"] == state_c["update_rng_state"]
    assert np.allclose(state_2["norm_state"]["mean"], state_c["norm_state"]["mean"], atol=1e-6)
    assert np.allclose(state_2["norm_state"]["var"], state_c["norm_state"]["var"], atol=1e-6)
    for k in state_c["model_state_dict"]:
        assert torch.allclose(state_2["model_state_dict"][k], state_c["model_state_dict"][k], atol=1e-5)

    # Session 3 on completed checkpoint prints TRAINING COMPLETE and does not restart or append rows
    capsys.readouterr()
    with patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("Should not run BC!")), \
         patch.object(train_cli, "ppo_update", side_effect=AssertionError("Should not run PPO update!")):
        monkeypatch.setattr(sys, "argv", _base_mock_argv(split_dir, iterations=4, per_run=2))
        assert train_cli.main() == 0
    captured = capsys.readouterr().out
    assert "TRAINING COMPLETE" in captured
    with open(split_dir / "train_log.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_auto_resume_fresh_flag_and_config_compatibility(monkeypatch, tmp_path):
    """Verify strict config compatibility checks on resume and explicit --fresh override."""
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    out_dir = tmp_path / "compat"
    monkeypatch.setattr(sys, "argv", _base_mock_argv(out_dir, iterations=4, per_run=1, max_steps=10))
    assert train_cli.main() == 0

    # Changing seed, scenarios, lr, bc-seeds, episodes-per-iter, or total iterations must fail strictly
    for bad_flag in (
        ["--seed", "99"],
        ["--scenarios", "inspection"],
        ["--bc-seeds", "2"],
        ["--val-seeds-count", "2"],
        ["--episodes-per-iter", "6"],
        ["--max-steps", "20"],
        ["--iterations", "6"],
        ["--lr", "0.0001"],
        ["--kl-ref-coef", "0.2"],
    ):
        argv = _base_mock_argv(out_dir, iterations=4, per_run=1, max_steps=10)
        # Replace matching flag value
        flag_name = bad_flag[0]
        idx = argv.index(flag_name)
        argv[idx + 1] = bad_flag[1]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="Resume configuration mismatch|Resume seed mismatch"):
            train_cli.main()

    # Passing --fresh restarts from iteration 1 (attempt increments cleanly) even when checkpoint exists
    monkeypatch.setattr(sys, "argv", _base_mock_argv(out_dir, iterations=4, per_run=1, max_steps=10, extra=["--fresh"]))
    assert train_cli.main() == 0
    st = torch.load(out_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st["iteration"] == 1
    assert st["attempt"] == 2

    # Combining --fresh and --resume-from is rejected
    monkeypatch.setattr(
        sys,
        "argv",
        _base_mock_argv(out_dir, iterations=4, per_run=1, max_steps=10, extra=["--fresh", "--resume-from", str(out_dir / "trainer_state_last.pt")]),
    )
    with pytest.raises(ValueError, match="Cannot specify both --fresh and --resume-from"):
        train_cli.main()


def test_interrupted_iteration_recovery_and_real_cumulative_counters(monkeypatch, tmp_path):
    """Interrupted iter 3 preserves iter 2 state/counters atomically; retry completes iter 3 with cumulative logs."""
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-resume-test-secret")
    out_dir = tmp_path / "real_resume"

    # Run 1: real-LLM session completing iterations 1..2 (target=4)
    base_real_argv = [
        "train_ppo_acds.py",
        "--real-llm",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "1",
        "--iterations", "4",
        "--iterations-per-run", "2",
        "--episodes-per-iter", "3",
        "--eval-interval", "2",
        "--max-steps", "6",
        "--scenarios", "logistics",
        "--out", str(out_dir),
    ]
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True):
        monkeypatch.setattr(sys, "argv", list(base_real_argv))
        assert train_cli.main() == 0

    m1 = json.loads((out_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
    cloud_calls_iter2 = m1["llm_verification_counters"]["cloud_real_calls"]
    dev_calls_iter2 = m1["llm_verification_counters"]["device_real_calls"]
    ep_logs_iter2 = len(m1["episode_logs"])
    assert m1["ppo_settings"]["last_completed_iteration"] == 2
    assert m1["status"] == "VALID"

    # Simulate crash mid-iteration 3 inside ppo_update AFTER rollouts ran
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True), \
         patch.object(train_cli, "ppo_update", side_effect=RuntimeError("Colab disconnect mid-iter-3")):
        monkeypatch.setattr(sys, "argv", list(base_real_argv))
        with pytest.raises(RuntimeError, match="Colab disconnect mid-iter-3"):
            train_cli.main()

    # trainer_state_last.pt and train_log.csv must still be intact at iteration 2!
    state_after_crash = torch.load(out_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert state_after_crash["iteration"] == 2
    assert state_after_crash["llm_counters"]["failed_episodes"] == 0
    with open(out_dir / "train_log.csv", encoding="utf-8") as f:
        assert [int(r["iteration"]) for r in csv.DictReader(f)] == [1, 2]

    # Recovery session (iterations-per-run 1 -> completes iteration 3 cleanly without repeating BC or 1..2)
    recovery_argv = list(base_real_argv)
    recovery_argv[recovery_argv.index("--iterations-per-run") + 1] = "1"
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True), \
         patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC must not repeat")):
        monkeypatch.setattr(sys, "argv", recovery_argv)
        assert train_cli.main() == 0

    m3 = json.loads((out_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
    assert m3["status"] == "VALID"
    assert m3["ppo_settings"]["last_completed_iteration"] == 3
    assert m3["llm_verification_counters"]["cloud_real_calls"] > cloud_calls_iter2
    assert m3["llm_verification_counters"]["device_real_calls"] > dev_calls_iter2
    assert m3["llm_verification_counters"]["failed_episodes"] == 0
    assert len(m3["episode_logs"]) > ep_logs_iter2
    with open(out_dir / "train_log.csv", encoding="utf-8") as f:
        assert [int(r["iteration"]) for r in csv.DictReader(f)] == [1, 2, 3]


def test_atomic_save_preserves_previous_valid_checkpoint_on_failure(tmp_path):
    """If verification fails during checkpoint save, previous valid checkpoint remains untouched."""
    torch = pytest.importorskip("torch")
    from experiments.train_ppo_acds import _atomic_save_trainer_state
    from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic, save_checkpoint

    # 1. Policy save_checkpoint atomic guard
    ckpt = tmp_path / "acds_policy.pt"
    model = build_actor_critic()
    norm = RunningNorm()
    save_checkpoint(ckpt, model, norm, {"iteration": 1, "promoted": False})

    with patch("torch.load", side_effect=RuntimeError("corrupt verify")):
        with pytest.raises(RuntimeError, match="corrupt verify"):
            save_checkpoint(ckpt, model, norm, {"iteration": 2, "promoted": False})
    meta_still_iter1 = json.loads(ckpt.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta_still_iter1["iteration"] == 1
    assert not any(tmp_path.glob(".*.tmp.*"))

    # 2. Trainer state atomic guard
    st_path = tmp_path / "trainer_state_last.pt"
    torch.save({"iteration": 2, "ok": True}, st_path)
    with patch("torch.load", return_value={"incomplete": True}):
        with pytest.raises(RuntimeError, match="missing required keys"):
            _atomic_save_trainer_state(st_path, {"iteration": 3})
    preserved = torch.load(st_path, map_location="cpu", weights_only=False)
    assert preserved["iteration"] == 2
    assert not any(tmp_path.glob(".*.tmp.*"))
