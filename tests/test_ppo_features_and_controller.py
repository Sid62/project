"""Tests for PPO features, RNG isolation, checkpoint roundtrip, fallback, and seed guards."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from src.config import get_thresholds
from src.rl.mock_runner import run_mock_episode
from src.rl.ppo_acds.controller import PPOModeController
from src.rl.ppo_acds.features import FEATURE_VERSION, OBS_DIM
from src.rl.ppo_acds.seeds import (
    OFFICIAL_EVAL_SEEDS,
    SCENARIOS,
    TEST_SEEDS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    assert_valid_train_val_seeds,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_features_finite_and_shape(scenario: str):
    th = get_thresholds()
    ctrl = PPOModeController(
        model=None,
        norm=None,
        shadow=True,
        record_transitions=True,
        force_margin=0.05,
    )
    res = run_mock_episode(
        config_name="A5",
        scenario=scenario,
        seed=1,
        max_steps=200,
        controller=ctrl,
        thresholds=th,
    )
    traj = res["trajectory"]
    assert len(traj) == res["metrics"]["steps"]
    for step_rec in traj:
        obs = step_rec["obs"]
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
    assert FEATURE_VERSION == 1


def test_controller_no_global_rng():
    torch = pytest.importorskip("torch")
    from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic

    model = build_actor_critic()
    norm = RunningNorm()
    gen = torch.Generator().manual_seed(77)

    for stochastic_gen in (None, gen):
        ctrl = PPOModeController(
            model=model,
            norm=norm,
            stochastic_generator=stochastic_gen,
            force_margin=0.05,
        )
        random.seed(999)
        np.random.seed(999)
        py_state_before = random.getstate()
        np_state_before = np.random.get_state()

        obs = np.linspace(-0.5, 0.5, OBS_DIM, dtype=np.float32)
        for step in range(25):
            ctrl.decide(
                obs=obs,
                rule_mode=0,
                guards_ok=True,
                cqi_history=[0.64, 0.65, 0.64, 0.65],
                current_mode=0,
                step=10 + step,
                last_switch_step=0,
                min_dwell_steps=5,
                persistence_window=4,
                theta_down=0.61,
                theta_up=0.69,
            )

        py_state_after = random.getstate()
        np_state_after = np.random.get_state()
        assert py_state_before == py_state_after
        assert np_state_before[0] == np_state_after[0]
        assert np.array_equal(np_state_before[1], np_state_after[1])
        assert np_state_before[2:] == np_state_after[2:]


def test_policy_deterministic_inference_and_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from src.rl.ppo_acds.policy import (
        RunningNorm,
        build_actor_critic,
        compute_thresholds_hash,
        load_checkpoint,
        save_checkpoint,
    )

    th = get_thresholds()
    model = build_actor_critic()
    norm = RunningNorm()
    rng = np.random.Generator(np.random.PCG64(11))
    norm.update(rng.normal(size=(50, OBS_DIM)).astype(np.float32))

    ckpt_pt = tmp_path / "roundtrip.pt"
    save_checkpoint(
        ckpt_pt,
        model,
        norm,
        {"thresholds_hash": compute_thresholds_hash(th), "promoted": True, "training_attempt": 1},
    )
    loaded_model, loaded_norm, meta = load_checkpoint(
        ckpt_pt, allow_unpromoted=False, expected_thresholds_hash=compute_thresholds_hash(th)
    )
    assert meta["promoted"] is True

    raw = rng.normal(size=(10, OBS_DIM)).astype(np.float32)
    x1 = torch.from_numpy(norm.normalize(raw))
    x2 = torch.from_numpy(loaded_norm.normalize(raw))
    assert np.allclose(x1.numpy(), x2.numpy())

    with torch.no_grad():
        l1, v1 = model(x1)
        l2, v2 = loaded_model(x2)
        l3, v3 = loaded_model(x2)
    assert torch.allclose(l1, l2)
    assert torch.allclose(v1, v2)
    assert torch.allclose(l2, l3)
    assert torch.allclose(v2, v3)


def test_fallback_on_bad_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.rl.ppo_acds.policy import (
        RunningNorm,
        build_actor_critic,
        compute_thresholds_hash,
        save_checkpoint,
    )

    th = get_thresholds()

    # 1. Missing checkpoint
    with pytest.warns(RuntimeWarning):
        ctrl_missing = PPOModeController.from_config(th, checkpoint_path=tmp_path / "does_not_exist.pt")
    assert ctrl_missing.model is None

    # 2. Unpromoted checkpoint refused unless allowed
    unprom_pt = tmp_path / "unprom.pt"
    m = build_actor_critic()
    rn = RunningNorm()
    save_checkpoint(
        unprom_pt, m, rn, {"thresholds_hash": compute_thresholds_hash(th), "promoted": False}
    )
    with pytest.warns(RuntimeWarning):
        ctrl_unprom = PPOModeController.from_config(th, checkpoint_path=unprom_pt, allow_unpromoted=False)
    assert ctrl_unprom.model is None

    # 3. Feature-version mismatch
    bad_ver_pt = tmp_path / "bad_ver.pt"
    _, meta_p = save_checkpoint(
        bad_ver_pt, m, rn, {"thresholds_hash": compute_thresholds_hash(th), "promoted": True}
    )
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["feature_version"] = 999
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.warns(RuntimeWarning):
        ctrl_badver = PPOModeController.from_config(th, checkpoint_path=bad_ver_pt, allow_unpromoted=True)
    assert ctrl_badver.model is None

    # 4. Corrupt checkpoint
    corrupt_pt = tmp_path / "corrupt.pt"
    corrupt_pt.write_bytes(b"not a valid torch checkpoint")
    corrupt_pt.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "feature_version": FEATURE_VERSION,
                "obs_dim": OBS_DIM,
                "thresholds_hash": compute_thresholds_hash(th),
                "promoted": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning):
        ctrl_corrupt = PPOModeController.from_config(th, checkpoint_path=corrupt_pt)
    assert ctrl_corrupt.model is None

    # Verify fallback to rule & counter increment on decide() without raising
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    chosen = ctrl_unprom.decide(
        obs=obs,
        rule_mode=1,
        guards_ok=True,
        cqi_history=[0.57, 0.58, 0.59, 0.58],
        current_mode=0,
        step=15,
        last_switch_step=0,
        min_dwell_steps=5,
        persistence_window=4,
        theta_down=0.61,
        theta_up=0.69,
    )
    assert chosen == 1
    assert ctrl_unprom.diagnostics()["ppo_fallback_count"] == 1


def test_seed_partition_guard():
    assert_valid_train_val_seeds(TRAIN_SEEDS, label="train")
    assert_valid_train_val_seeds(VAL_SEEDS, label="val")
    for bad in (OFFICIAL_EVAL_SEEDS[0], OFFICIAL_EVAL_SEEDS[-1], TEST_SEEDS[0], TEST_SEEDS[-1]):
        with pytest.raises(ValueError, match="Seed leakage"):
            assert_valid_train_val_seeds([1001, bad, 1002], label="bad")
