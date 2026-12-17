"""Tests for automatic PPO checkpoint detection, --iterations-per-run, strict config compatibility, and atomic saves."""

from __future__ import annotations

import copy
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

    # Changing seed, scenarios, lr, bc-seeds, episodes-per-iter, or shrinking total_iterations must fail strictly
    for bad_flag in (
        ["--seed", "99"],
        ["--scenarios", "inspection"],
        ["--bc-seeds", "2"],
        ["--val-seeds-count", "2"],
        ["--episodes-per-iter", "6"],
        ["--max-steps", "20"],
        ["--iterations", "1"],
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


def test_checkpoint_extension_2_to_40_schedule_continuity_and_notebook(monkeypatch, tmp_path, capsys):
    """Test §10 items 1-17: extend 2-iter checkpoint -> 40 with 2-iter sessions, no LR/ent jump, state & logs preserved."""
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    smoke_dir = tmp_path / "checkpoints" / "ppo_real_smoke" / "seed_42"

    # 1. Create initial checkpoint at iteration 2 with total target 2 (attempt=2 by doing fresh attempt 1 then --fresh attempt 2)
    init_argv = [
        "train_ppo_acds.py",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "2",
        "--iterations", "2",
        "--episodes-per-iter", "3",
        "--eval-interval", "1",
        "--max-steps", "12",
        "--scenarios", "logistics",
        "--out", str(smoke_dir),
    ]
    monkeypatch.setattr(sys, "argv", list(init_argv))
    assert train_cli.main() == 0
    monkeypatch.setattr(sys, "argv", list(init_argv) + ["--fresh"])
    assert train_cli.main() == 0

    st2 = torch.load(smoke_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st2["iteration"] == 2
    assert st2["attempt"] == 2
    assert st2["run_config_signature"]["total_iterations"] == 2

    bc_npz_bytes = (smoke_dir / "bc_dataset.npz").read_bytes()
    bc_pt_bytes = (smoke_dir / "bc_policy.pt").read_bytes()
    bc_meta_bytes = (smoke_dir / "bc_policy.meta.json").read_bytes()
    with open(smoke_dir / "train_log.csv", encoding="utf-8") as f:
        csv_rows_1_2 = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in csv_rows_1_2] == [1, 2]
    lr_iter2 = float(csv_rows_1_2[-1]["lr"])
    assert lr_iter2 == pytest.approx(0.00015, abs=1e-7)
    ent_iter2 = float(st2["scheduler_state"]["last_entropy"])
    assert ent_iter2 == pytest.approx(0.005, abs=1e-7)

    prev_opt_state = st2["optimizer_state_dict"]
    prev_sample_rng = st2["sample_rng_state"]
    prev_update_rng = st2["update_rng_state"]
    prev_seeds_len = len(st2["ppo_train_seeds_used"])
    prev_ep_logs_len = len(st2["episode_logs"])
    prev_episodes_cnt = int(st2["llm_counters"]["episodes"])

    # Also keep a copy of st2 + artifacts to test iterations_per_run=4 schedule invariance below
    alt_dir = tmp_path / "alt_per_run"
    alt_dir.mkdir(parents=True, exist_ok=True)
    for item in smoke_dir.iterdir():
        if item.is_file():
            (alt_dir / item.name).write_bytes(item.read_bytes())

    # 2-13. Extend 2 -> 40 with session budget 2 (iterations 3..4)
    extend_argv = [
        "train_ppo_acds.py",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "2",
        "--iterations", "40",
        "--iterations-per-run", "2",
        "--episodes-per-iter", "3",
        "--eval-interval", "1",
        "--max-steps", "12",
        "--scenarios", "logistics",
        "--out", str(smoke_dir),
    ]
    ent_seen_ext: list[tuple[int, float]] = []
    orig_update = train_cli.ppo_update

    def _spy_ppo_update(**kwargs):
        ent_seen_ext.append((int(kwargs["hp"].hidden_dim), float(kwargs["entropy_coef"])))
        return orig_update(**kwargs)

    capsys.readouterr()
    with patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC collect repeated!")), \
         patch.object(train_cli, "train_bc", side_effect=AssertionError("BC train repeated!")), \
         patch.object(train_cli, "ppo_update", side_effect=_spy_ppo_update):
        monkeypatch.setattr(sys, "argv", list(extend_argv))
        assert train_cli.main() == 0

    out_txt = capsys.readouterr().out
    for expected_line in (
        "[RESUME] Existing checkpoint detected",
        "[RESUME] Previous completed iteration: 2",
        "[RESUME] New total training target: 40",
        "[RESUME] Next iteration: 3",
        "[RESUME] Previous BC training will be skipped",
        "[RESUME] Optimizer and RNG states restored",
        "[RESUME] Previous training logs preserved",
    ):
        assert expected_line in out_txt

    # Confirm BC untouched, attempt unchanged, iter completed = 4, optimizer & RNG progressed from restored states
    assert (smoke_dir / "bc_dataset.npz").read_bytes() == bc_npz_bytes
    assert (smoke_dir / "bc_policy.pt").read_bytes() == bc_pt_bytes
    assert (smoke_dir / "bc_policy.meta.json").read_bytes() == bc_meta_bytes

    st4 = torch.load(smoke_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st4["iteration"] == 4
    assert st4["attempt"] == 2
    assert st4["run_config_signature"]["total_iterations"] == 40
    assert st4["sample_rng_state"] != prev_sample_rng
    assert st4["update_rng_state"] != prev_update_rng
    assert len(st4["ppo_train_seeds_used"]) == prev_seeds_len + 6
    assert int(st4["llm_counters"]["episodes"]) >= prev_episodes_cnt
    # If optimizer had prior param state, verify state keys preserved/progressed
    assert len(st4["optimizer_state_dict"]["param_groups"]) == len(prev_opt_state["param_groups"])

    man4 = json.loads((smoke_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
    assert man4["ppo_settings"]["iterations"] == 40
    assert man4["ppo_settings"]["last_completed_iteration"] == 4
    assert man4["ppo_settings"]["training_attempt"] == 2
    assert len(man4["episode_logs"]) == prev_ep_logs_len

    with open(smoke_dir / "train_log.csv", encoding="utf-8") as f:
        csv_rows_1_4 = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in csv_rows_1_4] == [1, 2, 3, 4]
    assert csv_rows_1_4[:2] == csv_rows_1_2

    lr_iter3 = float(csv_rows_1_4[2]["lr"])
    lr_iter4 = float(csv_rows_1_4[3]["lr"])
    assert lr_iter3 <= lr_iter2  # must NOT jump upward!
    assert lr_iter4 < lr_iter3
    assert ent_seen_ext[0][1] <= ent_iter2  # must NOT jump upward!
    assert ent_seen_ext[1][1] < ent_seen_ext[0][1]

    # 14. Next session continues seamlessly at iterations 5..6 without re-rebasing schedule
    ent_seen_sess3: list[float] = []

    def _spy_sess3(**kwargs):
        ent_seen_sess3.append(float(kwargs["entropy_coef"]))
        return orig_update(**kwargs)

    with patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC collect repeated!")), \
         patch.object(train_cli, "train_bc", side_effect=AssertionError("BC train repeated!")), \
         patch.object(train_cli, "ppo_update", side_effect=_spy_sess3):
        monkeypatch.setattr(sys, "argv", list(extend_argv))
        assert train_cli.main() == 0

    st6 = torch.load(smoke_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st6["iteration"] == 6
    assert st6["attempt"] == 2
    assert st6["scheduler_state"]["anchor_iter"] == 2  # NOT rebased again!
    with open(smoke_dir / "train_log.csv", encoding="utf-8") as f:
        csv_rows_1_6 = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in csv_rows_1_6] == [1, 2, 3, 4, 5, 6]
    assert float(csv_rows_1_6[4]["lr"]) < lr_iter4
    assert ent_seen_sess3[0] < ent_seen_ext[1][1]

    # Compare schedule invariance: one 4-iter extension session (iterations 3..6) gives identical LR & entropy
    alt_argv = list(extend_argv)
    alt_argv[alt_argv.index("--iterations-per-run") + 1] = "4"
    alt_argv[alt_argv.index("--out") + 1] = str(alt_dir)
    monkeypatch.setattr(sys, "argv", alt_argv)
    assert train_cli.main() == 0
    with open(alt_dir / "train_log.csv", encoding="utf-8") as f:
        alt_rows = list(csv.DictReader(f))
    assert [r["lr"] for r in alt_rows] == [r["lr"] for r in csv_rows_1_6]

    # Test legacy checkpoint compatibility (without run_config_signature & scheduler_state)
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    for item in smoke_dir.iterdir():
        if item.is_file():
            (legacy_dir / item.name).write_bytes(item.read_bytes())
    leg_st = torch.load(legacy_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    leg_st.pop("run_config_signature", None)
    leg_st.pop("scheduler_state", None)
    # Pretend legacy checkpoint stopped at iter 2 with target 2
    leg_st["iteration"] = 2
    leg_st["total_iterations"] = 2
    leg_st["log_rows"] = leg_st["log_rows"][:2]
    torch.save(leg_st, legacy_dir / "trainer_state_last.pt")
    leg_man = json.loads((legacy_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
    leg_man["ppo_settings"]["iterations"] = 2
    (legacy_dir / "real_run_manifest.json").write_text(json.dumps(leg_man, indent=2), encoding="utf-8")
    leg_argv = list(extend_argv)
    leg_argv[leg_argv.index("--out") + 1] = str(legacy_dir)
    monkeypatch.setattr(sys, "argv", leg_argv)
    assert train_cli.main() == 0
    leg_after = torch.load(legacy_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert leg_after["iteration"] == 4
    assert float(leg_after["log_rows"][2]["lr"]) <= lr_iter2

    # 15. Checkpoint already at iteration 40 prints TRAINING COMPLETE and does not restart
    st40 = dict(st6, iteration=40, total_iterations=40)
    torch.save(st40, smoke_dir / "trainer_state_last.pt")
    capsys.readouterr()
    with patch.object(train_cli, "ppo_update", side_effect=AssertionError("Must not update at target 40")):
        monkeypatch.setattr(sys, "argv", list(extend_argv))
        assert train_cli.main() == 0
    assert "TRAINING COMPLETE" in capsys.readouterr().out

    # 16. Corrupted checkpoint or orphaned directory refuses to start fresh unless --fresh
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "trainer_state_last.pt").write_bytes(b"corrupted bytes")
    bad_argv = list(extend_argv)
    bad_argv[bad_argv.index("--out") + 1] = str(corrupt_dir)
    monkeypatch.setattr(sys, "argv", bad_argv)
    with pytest.raises(RuntimeError, match="invalid or unreadable"):
        train_cli.main()

    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "train_log.csv").write_text("iteration\n1\n", encoding="utf-8")
    bad_argv2 = list(extend_argv)
    bad_argv2[bad_argv2.index("--out") + 1] = str(orphan_dir)
    monkeypatch.setattr(sys, "argv", bad_argv2)
    with pytest.raises(FileNotFoundError, match="Refusing to silently start fresh"):
        train_cli.main()

    # 17. Verify Colab notebook targets checkpoints/ppo_real_smoke/seed_42, auto-resumes, no GitHub auth/push
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "daca_hmas_ppo_acds.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        c29 = "".join(nb["cells"][29]["source"])
        c33 = "".join(nb["cells"][33]["source"])
        assert "checkpoints/ppo_real_smoke/seed_" in c29
        assert "TOTAL_ITERATIONS = 40" in c29
        assert "ITERATIONS_PER_RUN = 2" in c29
        assert '"--iterations", str(TOTAL_ITERATIONS)' in c29
        assert '"--iterations-per-run", str(ITERATIONS_PER_RUN)' in c29
        assert '"--resume-reset-optimizer"' in c29
        assert '"--resume-entropy-start"' in c29
        assert '"--bc-seeds", "1"' in c29
        assert '"--val-seeds-count", "2"' in c29
        assert '"--episodes-per-iter", "3"' in c29
        assert '"--eval-interval", "1"' in c29
        assert '"--max-steps", "20"' in c29
        assert "--kl-ref-coef" not in c29 and "--lr" not in c29
        assert "git push" not in c29 and "git commit" not in c29
        assert "ppo_real_smoke" in c33
        assert "git push" not in c33 and "git commit" not in c33


def test_resume_zero_lr_checkpoint_with_fresh_optimizer_preserves_weights_and_updates(
    monkeypatch, tmp_path, capsys
):
    """Issue 1: Resume a completed checkpoint with last_lr=0 using --resume-reset-optimizer.

    Verifies:
      - Ordinary resume does NOT silently alter LR=0.0.
      - --resume-reset-optimizer preserves Actor-Critic model weights, RNG states,
        normalizer, ref policy, and training logs.
      - Resets Adam state, schedules remaining 6 iterations (11..16) with positive LR.
      - Logs effective_lr before every update and actually changes model weights.
    """
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    out_dir = tmp_path / "zero_lr_ckpt"
    base_argv = [
        "train_ppo_acds.py",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "2",
        "--iterations", "10",
        "--episodes-per-iter", "3",
        "--eval-interval", "5",
        "--max-steps", "12",
        "--scenarios", "logistics",
        "--out", str(out_dir),
    ]
    monkeypatch.setattr(sys, "argv", list(base_argv))
    assert train_cli.main() == 0

    st10_path = out_dir / "trainer_state_last.pt"
    st10 = torch.load(st10_path, map_location="cpu", weights_only=False)
    assert st10["iteration"] == 10

    # Simulate the exact degraded checkpoint described in Issue 1:
    # completed iteration=10, optimizer lr=0.0, scheduler start_lr=0.0, last_lr=0.0, CSV rows 4..10 zero LR
    for pg in st10["optimizer_state_dict"]["param_groups"]:
        pg["lr"] = 0.0
    st10["scheduler_state"]["start_lr"] = 0.0
    st10["scheduler_state"]["last_lr"] = 0.0
    st10["scheduler_state"]["anchor_iter"] = 4
    st10["scheduler_state"]["lr_anchor_iter"] = 4
    st10["scheduler_state"]["lr_mode"] = "continue"
    for row in st10["log_rows"]:
        if int(row["iteration"]) >= 4:
            row["lr"] = 0.0
    torch.save(st10, st10_path)
    with open(out_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(st10["log_rows"][0].keys()))
        w.writeheader()
        w.writerows(st10["log_rows"])

    saved_weights = {k: v.clone() for k, v in st10["model_state_dict"].items()}
    saved_ref_weights = {k: v.clone() for k, v in st10["ref_model_state_dict"].items()}
    saved_norm_state = dict(st10["norm_state"])
    saved_sample_rng = st10["sample_rng_state"]
    saved_update_rng = st10["update_rng_state"]

    # 1. Ordinary resume WITHOUT --resume-reset-optimizer must REFUSE to continue with LR=0.0 (zero API waste)
    ord_dir = tmp_path / "ord_copy"
    ord_dir.mkdir(parents=True, exist_ok=True)
    for item in out_dir.iterdir():
        if item.is_file():
            (ord_dir / item.name).write_bytes(item.read_bytes())

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ppo_acds.py",
            "--seed", "42",
            "--workers", "1",
            "--bc-seeds", "1",
            "--val-seeds-count", "2",
            "--iterations", "16",
            "--iterations-per-run", "1",
            "--episodes-per-iter", "3",
            "--eval-interval", "5",
            "--max-steps", "12",
            "--scenarios", "logistics",
            "--out", str(ord_dir),
        ],
    )
    with patch.object(train_cli, "run_tasks", side_effect=AssertionError("Zero-LR resume must fail before rollouts!")), \
         pytest.raises(RuntimeError, match="effective LR=0 <= 0.0"):
        train_cli.main()

    # 2. Explicit --resume-reset-optimizer --resume-lr 0.0003 --resume-entropy-start 0.01 over iterations 11..16
    with pytest.raises(ValueError, match="--resume-reset-optimizer"):
        monkeypatch.setattr(sys, "argv", base_argv + ["--resume-lr", "0.0003"])
        train_cli.main()
    with pytest.raises(ValueError, match="--resume-reset-optimizer"):
        monkeypatch.setattr(sys, "argv", base_argv + ["--resume-entropy-start", "0.01"])
        train_cli.main()

    pre_update_weights_seen: list[dict[str, Any]] = []
    update_stats_seen: list[dict[str, float]] = []
    opt_states_before_update: list[int] = []
    orig_ppo_update = train_cli.ppo_update

    def _spy_update(**kwargs):
        if not pre_update_weights_seen:
            pre_update_weights_seen.append(
                {k: v.detach().clone() for k, v in kwargs["model"].state_dict().items()}
            )
            opt_states_before_update.append(len(kwargs["optimizer"].state))
        stats = orig_ppo_update(**kwargs)
        update_stats_seen.append(dict(stats))
        return stats

    capsys.readouterr()
    with patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC must be skipped")), \
         patch.object(train_cli, "train_bc", side_effect=AssertionError("BC train must be skipped")), \
         patch.object(train_cli, "ppo_update", side_effect=_spy_update):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_ppo_acds.py",
                "--seed", "42",
                "--workers", "1",
                "--bc-seeds", "1",
                "--val-seeds-count", "2",
                "--iterations", "16",
                "--iterations-per-run", "2",
                "--episodes-per-iter", "3",
                "--eval-interval", "5",
                "--max-steps", "12",
                "--scenarios", "logistics",
                "--resume-reset-optimizer",
                "--resume-lr", "0.0003",
                "--resume-entropy-start", "0.01",
                "--out", str(out_dir),
            ],
        )
        assert train_cli.main() == 0

    res_out = capsys.readouterr().out
    assert "pre_update effective_lr=0.0003" in res_out
    assert "entropy_coef=0.01" in res_out
    assert "param_delta=" in res_out

    # Preserved restored weights identically before iteration 11 update, and fresh Adam state
    assert pre_update_weights_seen, "ppo_update was not called"
    for k, orig_tensor in saved_weights.items():
        assert torch.equal(pre_update_weights_seen[0][k], orig_tensor)
    assert opt_states_before_update[0] == 0  # fresh Adam had empty moment state before first step

    # Positive LR and actual model parameter change verified
    assert len(update_stats_seen) == 2
    assert update_stats_seen[0]["effective_lr"] == pytest.approx(0.0003, abs=1e-9)
    assert update_stats_seen[1]["effective_lr"] == pytest.approx(0.00025, abs=1e-9)
    assert update_stats_seen[0]["param_update_norm"] > 0.0
    assert update_stats_seen[0]["weights_changed"] == 1.0

    st12 = torch.load(out_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st12["iteration"] == 12
    assert st12["scheduler_state"]["lr_mode"] == "fresh"
    assert st12["scheduler_state"]["ent_mode"] == "fresh"
    assert st12["scheduler_state"]["lr_anchor_iter"] == 10
    assert st12["scheduler_state"]["optimizer_reset_count"] == 1
    assert float(st12["scheduler_state"]["last_lr"]) > 0.0
    assert float(st12["scheduler_state"]["last_entropy"]) > 0.0
    for k, ref_tensor in saved_ref_weights.items():
        assert torch.equal(st12["ref_model_state_dict"][k], ref_tensor)
    assert st12["norm_state"]["count"] >= saved_norm_state["count"]
    assert st12["sample_rng_state"] != saved_sample_rng
    assert st12["update_rng_state"] != saved_update_rng
    assert any(not torch.equal(st12["model_state_dict"][k], saved_weights[k]) for k in saved_weights)

    # 3. Continue remaining iterations 13..16 normally (NO reset flag -> optimizer NOT reset again)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ppo_acds.py",
            "--seed", "42",
            "--workers", "1",
            "--bc-seeds", "1",
            "--val-seeds-count", "2",
            "--iterations", "16",
            "--iterations-per-run", "4",
            "--episodes-per-iter", "3",
            "--eval-interval", "5",
            "--max-steps", "12",
            "--scenarios", "logistics",
            "--out", str(out_dir),
        ],
    )
    assert train_cli.main() == 0

    st16 = torch.load(out_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st16["scheduler_state"]["optimizer_reset_count"] == 1  # NOT incremented on subsequent sessions

    with open(out_dir / "train_log.csv", encoding="utf-8") as f:
        rows_1_16 = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in rows_1_16] == list(range(1, 17))
    resumed_lrs = [float(r["lr"]) for r in rows_1_16[10:16]]
    expected_lrs = [0.0003 * (6 - k) / 6.0 for k in range(6)]
    resumed_ents = [float(r["entropy_coef"]) for r in rows_1_16[10:16]]
    expected_ents = [0.01 * (6 - k) / 6.0 for k in range(6)]
    for got, exp in zip(resumed_lrs, expected_lrs):
        assert got == pytest.approx(exp, abs=1e-7)
        assert got > 0.0
    for got_e, exp_e in zip(resumed_ents, expected_ents):
        assert got_e == pytest.approx(exp_e, abs=1e-7)
    for row in rows_1_16[10:16]:
        assert float(row["param_update_norm"]) > 0.0
        assert int(row["weights_changed"]) == 1
        assert "policy_loss" in row and row["policy_loss"] != ""
        assert "value_loss" in row and row["value_loss"] != ""


def test_checkpoint_compatibility_nvidia_tokens_vs_acds_thresholds():
    """NVIDIA completion token changes preserve RL compatibility; ACDS/C1 threshold changes are rejected."""
    pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli
    from src.config import get_thresholds
    from src.rl.ppo_acds.policy import compute_thresholds_hash

    th_base = copy.deepcopy(get_thresholds())
    th_token_mod = copy.deepcopy(th_base)
    th_token_mod["optimizations"]["constrained_output"]["max_completion_tokens"] = 1024
    assert compute_thresholds_hash(th_token_mod) == compute_thresholds_hash(th_base)

    th_c1_mod = copy.deepcopy(th_base)
    th_c1_mod["C1"] = float(th_base["C1"]) + 10.0
    assert compute_thresholds_hash(th_c1_mod) != compute_thresholds_hash(th_base)

    th_acds_mod = copy.deepcopy(th_base)
    th_acds_mod["acds"]["cqi_crossover"] = 0.55
    assert compute_thresholds_hash(th_acds_mod) != compute_thresholds_hash(th_base)

    # Existing real-smoke checkpoint remains compatible with current repository thresholds
    ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "ppo_real_smoke" / "seed_42"
    if (ckpt_dir / "trainer_state_last.pt").exists():
        import torch
        st = torch.load(ckpt_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
        args = train_cli.build_arg_parser().parse_args([
            "--real-llm", "--seed", "42", "--bc-seeds", "1", "--val-seeds-count", "2",
            "--iterations", "40", "--iterations-per-run", "2", "--episodes-per-iter", "3",
            "--eval-interval", "1", "--max-steps", "20", "--out", str(ckpt_dir),
        ])
        sig = train_cli._build_run_config_signature(
            args=args,
            active_scenarios=("logistics", "inspection", "search_rescue"),
            val_seeds=[5001, 5002],
            hp=train_cli.PPOHyperparams.from_thresholds(th_base),
            th_hash=compute_thresholds_hash(th_base),
            real_llm_config={
                "cloud_provider": args.cloud_provider,
                "cloud_model": args.cloud_model,
                "cloud_base_url": args.cloud_base_url,
                "device_provider": args.device_provider,
                "device_model": args.device_model,
                "max_fallback_rate": 0.0,
            },
        )
        saved_target = train_cli._verify_resume_compatibility(st, sig, out_dir=ckpt_dir)
        assert saved_target == 10

        bad_sig = dict(sig, thresholds_hash=compute_thresholds_hash(th_c1_mod))
        with pytest.raises(ValueError, match="thresholds_hash"):
            train_cli._verify_resume_compatibility(st, bad_sig, out_dir=ckpt_dir)


def test_real_smoke_seed42_copy_recovers_to_iter_11_12_then_13_14(monkeypatch, tmp_path):
    """End-to-end mocked-transport recovery on a copy of checkpoints/ppo_real_smoke/seed_42 (without altering original)."""
    torch = pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli
    from src.llm.cloud_llm_client import CloudLLMClient
    from src.llm.device_llm_client import DeviceLLMClient
    from tests.test_real_llm_ppo import _fake_cloud_api, _fake_vllm_call

    src_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "ppo_real_smoke" / "seed_42"
    if not (src_dir / "trainer_state_last.pt").exists():
        pytest.skip("checkpoints/ppo_real_smoke/seed_42 not present")

    copy_dir = tmp_path / "seed_42_copy"
    copy_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            (copy_dir / item.name).write_bytes(item.read_bytes())

    st10 = torch.load(copy_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    w10 = {k: v.clone() for k, v in st10["model_state_dict"].items()}

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-recovery-secret")
    rec_argv = [
        "train_ppo_acds.py",
        "--real-llm",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "2",
        "--iterations", "40",
        "--iterations-per-run", "2",
        "--episodes-per-iter", "3",
        "--eval-interval", "1",
        "--max-steps", "20",
        "--vllm-base-url", "http://127.0.0.1:8000/v1",
        "--resume-reset-optimizer",
        "--resume-lr", "0.0003",
        "--resume-entropy-start", "0.01",
        "--out", str(copy_dir),
    ]
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True), \
         patch.object(train_cli, "collect_bc_dataset", side_effect=AssertionError("BC must be skipped")), \
         patch.object(train_cli, "train_bc", side_effect=AssertionError("BC train must be skipped")):
        monkeypatch.setattr(sys, "argv", rec_argv)
        assert train_cli.main() == 0

        st12 = torch.load(copy_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
        assert st12["iteration"] == 12
        assert st12["attempt"] == 2
        assert st12["scheduler_state"]["optimizer_reset_count"] == 1
        assert float(st12["scheduler_state"]["last_lr"]) > 0.0
        assert any(not torch.equal(st12["model_state_dict"][k], w10[k]) for k in w10)

        # Subsequent session runs without reset flags and keeps optimizer_reset_count == 1
        next_argv = [a for a in rec_argv if a not in ("--resume-reset-optimizer", "--resume-lr", "0.0003", "--resume-entropy-start", "0.01")]
        monkeypatch.setattr(sys, "argv", next_argv)
        assert train_cli.main() == 0

    st14 = torch.load(copy_dir / "trainer_state_last.pt", map_location="cpu", weights_only=False)
    assert st14["iteration"] == 14
    assert st14["scheduler_state"]["optimizer_reset_count"] == 1
    with open(copy_dir / "train_log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in rows] == list(range(1, 15))
    assert float(rows[10]["lr"]) == pytest.approx(0.0003, abs=1e-7)
    assert float(rows[12]["lr"]) == pytest.approx(0.0003 * 28.0 / 30.0, abs=1e-7)
    assert float(rows[10]["entropy_coef"]) == pytest.approx(0.01, abs=1e-7)
    for r in rows[10:14]:
        assert float(r["param_update_norm"]) > 0.0
        assert int(r["weights_changed"]) == 1




