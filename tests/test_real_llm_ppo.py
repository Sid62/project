"""Tests for strict real-LLM PPO-ACDS pipeline, provenance, and checkpointing (§10)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.coordination.orchestrator import CONFIGS, DACAConfig, DACAOrchestrator
from src.llm.cloud_llm_client import CloudLLMClient
from src.llm.device_llm_client import DeviceLLMClient
from src.llm.exceptions import ExperimentFailed
from src.rl.ppo_acds import bc as bc_mod
from src.rl.ppo_acds import workers as workers_mod
from src.rl.real_runner import run_real_episode, validate_real_llm_env


def _fake_cloud_api(prompt: str, system: str = "") -> tuple[str, int, int, int, bool]:
    pl = prompt.lower()
    if "coalition" in pl:
        return (
            json.dumps(
                {
                    "coalitions": [
                        {"coalition_id": 0, "members": ["uav_0", "vehicle_0", "robot_0"]}
                    ]
                }
            ),
            40,
            20,
            60,
            True,
        )
    return (
        json.dumps(
            {
                "assignments": {
                    "T_0": ["uav_0"],
                    "T_1": ["vehicle_0"],
                    "T_2": ["robot_0"],
                }
            }
        ),
        40,
        20,
        60,
        True,
    )


def _fake_vllm_call(self, prompt: str) -> tuple[str, int, int, int, bool]:
    pl = prompt.lower()
    managed = self.managed_agent_ids or [self.node_id]
    if "reallocate" in pl or "coalition reallocation" in pl:
        cids = self._extract_labeled_json(prompt, "Valid Coalition IDs")
        cid = int(cids[0]) if isinstance(cids, list) and cids else 0
        valid_agents = self._extract_labeled_json(prompt, "Agent ID order")
        members = [str(valid_agents[0])] if isinstance(valid_agents, list) and valid_agents else [managed[0]]
        rem_subtasks = self._extract_labeled_json(prompt, "Remaining incomplete subtasks")
        if isinstance(rem_subtasks, list) and rem_subtasks:
            first_st = rem_subtasks[0]
            subtasks = [str(first_st.get("id", first_st.get("subtask_id", "")))] if isinstance(first_st, dict) else [str(first_st)]
        else:
            valid_subtasks = self._extract_labeled_json(prompt, "Valid Remaining Subtask IDs")
            subtasks = [str(valid_subtasks[0])] if isinstance(valid_subtasks, list) and valid_subtasks else []
        return (
            json.dumps({"coalitions": [{"coalition_id": cid, "members": members, "subtasks": subtasks}]}),
            25,
            15,
            40,
            True,
        )
    if "decompose" in pl or "task decomposer" in pl:
        return (
            json.dumps({"assignments": {"T_0": [managed[0]]}}),
            25,
            12,
            37,
            True,
        )
    if "plan_local" in pl or "plan locally" in pl:
        return (
            json.dumps(
                {
                    "action": "plan_local",
                    "domain": self.node_id,
                    "assignments": {aid: "T_0" for aid in managed},
                    "plan_version": 1,
                }
            ),
            30,
            15,
            45,
            True,
        )
    if "review" in pl and "peer" in pl:
        return json.dumps({"approved": True, "revision": {}, "comments": "ok"}), 20, 10, 30, True
    if "merge" in pl and "peer" in pl:
        return json.dumps({"merged_plan": {"assignments": {}, "subtasks": []}, "version": 2}), 20, 10, 30, True
    if "respond" in pl and "peer" in pl:
        return json.dumps({"response_type": "ack", "payload": {}, "local_decision": {}}), 20, 10, 30, True
    if "coalition" in pl and "dispatch" not in pl:
        return json.dumps({"coalitions": [{"coalition_id": 0, "members": list(managed)}]}), 20, 10, 30, True
    return json.dumps({"dispatched": True, "assignments": {}}), 20, 10, 30, True


def test_1_missing_nvidia_credentials_raises(monkeypatch):
    """1. Missing NVIDIA_API_KEY causes an explicit error and never falls back to mock."""
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        validate_real_llm_env()

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        DACAConfig(use_mock=False, cloud_provider="nvidia").to_run_config(
            llm_cfg={"use_mock": False, "cloud": {"provider": "nvidia", "api_key_env": "NVIDIA_API_KEY"}}
        )

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        DACAConfig(strict_real_llm=True, cloud_provider="nvidia", device_provider="vllm").to_run_config(
            llm_cfg={"use_mock": True}
        )

    # Also verify to_run_config(use_mock=None) never silently flips mock_flag=True when llm.yaml has use_mock=False
    rc = DACAConfig().to_run_config(
        llm_cfg={"use_mock": False, "cloud": {"provider": "nvidia", "api_key_env": "NVIDIA_API_KEY"}}
    )
    assert rc.use_mock is False

    # Running orchestrator in real mode without key raises
    orch = DACAOrchestrator("logistics", "oscillatory", 1, CONFIGS["A5"], max_steps=5)
    assert orch.cloud_llm.config["use_mock"] is False
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        orch.run()


def test_2_failed_vllm_and_cloud_do_not_produce_mock():
    """2. Failed vLLM / Cloud calls terminate with ExperimentFailed and never call _mock_response."""
    dev = DeviceLLMClient(
        node_id="uav",
        managed_agent_ids=["uav_0"],
        config={
            "use_mock": False,
            "cache_responses": False,
            "device": {"provider": "vllm", "model": "Qwen/Qwen2.5-3B-Instruct", "base_url": "http://127.0.0.1:8000/v1"},
        },
    )
    with patch.object(dev, "_vllm_call", side_effect=ConnectionError("vLLM down")), \
         patch.object(dev, "_mock_response", side_effect=AssertionError("Must not call _mock_response")):
        with pytest.raises(ExperimentFailed):
            dev.complete("Dispatch agents", caller="dispatch")

    assert dev.usage.successful_calls == 0
    assert dev.usage.device_api_calls == 0
    assert dev.usage.device_inference_calls == 0
    assert dev.usage.mock_responses == 0
    assert dev.usage.failed_calls == 1
    assert dev.usage.provider_failures == 1

    cloud = CloudLLMClient(
        config={
            "use_mock": False,
            "cache_responses": False,
            "cloud": {"provider": "nvidia", "model": "nvidia/nemotron-3.5-lightning-30b-a3b"},
        },
        max_retries=2,
        backoff_base=0.0,
    )
    with patch.object(cloud, "_api_call", side_effect=TimeoutError("NVIDIA timeout")), \
         patch.object(cloud, "_mock_response", side_effect=AssertionError("Must not call _mock_response")):
        with pytest.raises(ExperimentFailed):
            cloud.complete("Plan tasks", caller="decompose")

    assert cloud.usage.successful_calls == 0
    assert cloud.usage.cloud_api_calls == 0
    assert cloud.usage.mock_responses == 0
    assert cloud.usage.failed_calls == 1
    assert cloud.usage.provider_failures == 1


def test_3_real_worker_never_invokes_mock_runner(monkeypatch):
    """3. Real worker routes exclusively through run_real_episode, never run_mock_episode."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-secret")
    called = {"real": 0}

    def _fake_real(**kwargs):
        called["real"] += 1
        return {
            "metrics": {"scenario": kwargs["scenario"], "seed": kwargs["seed"], "success_rate": 50.0, "steps": 5, "switch_count": 0, "cloud_planning_calls": 2},
            "trajectory": [],
            "diagnostics": {},
            "llm_verification": {"cloud_real_calls": 2, "device_real_calls": 3, "mock_responses": 0, "fallback_responses": 0, "provider_failures": 0, "cache_hits": 0, "is_valid": True},
        }

    with patch.object(workers_mod, "run_mock_episode", side_effect=AssertionError("run_mock_episode must not be called")), \
         patch.object(workers_mod, "run_real_episode", side_effect=_fake_real):
        out = workers_mod._run_worker_task(
            {
                "task_index": 0,
                "mode_kind": "a5",
                "scenario": "logistics",
                "seed": 1,
                "max_steps": 5,
                "real_llm": True,
            }
        )
    assert called["real"] == 1
    assert out["llm_verification"]["is_valid"] is True


def test_4_5_6_bc_ppo_and_val_use_real_runner_and_7_no_cache(monkeypatch):
    """4, 5, 6, 7. BC, PPO, validation use real runner, with zero cache/reuse in strict real mode."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-secret")

    with patch.object(workers_mod, "run_mock_episode", side_effect=AssertionError("Mock runner called in real mode!")), \
         patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True):
        # Test 7: run_real_episode twice on same scenario/seed has zero cache hits and zero reuse
        r1 = run_real_episode(config_name="A5", scenario="logistics", seed=1, max_steps=5)
        r2 = run_real_episode(config_name="A5", scenario="logistics", seed=1, max_steps=5)
        for r in (r1, r2):
            v = r["llm_verification"]
            assert v["is_valid"] is True
            assert v["mock_responses"] == 0
            assert v["fallback_responses"] == 0
            assert v["cache_hits"] == 0
            assert v["experience_reuse_hits"] == 0
            assert v["cloud_real_calls"] > 0
            assert v["device_real_calls"] > 0

        # Test 4: BC collection in real mode
        ds = bc_mod.collect_bc_dataset(seeds=[1001], scenarios=("logistics",), workers=1, max_steps=5, real_llm=True)
        assert ds["llm_summary"]["cloud_real_calls"] > 0
        assert ds["llm_summary"]["device_real_calls"] > 0
        assert ds["llm_summary"]["mock_responses"] == 0
        assert ds["llm_summary"]["cache_hits"] == 0

        # Test 6: Validation evaluation in real mode
        model, norm, _ = bc_mod.train_bc(ds, actor_epochs=5, critic_epochs=5, seed=42)
        val_res = bc_mod.evaluate_policy_vs_rule(
            model=model,
            norm=norm,
            seeds=[5001],
            scenarios=("logistics",),
            workers=1,
            max_steps=5,
            real_llm=True,
        )
        assert val_res["llm_summary"]["cloud_real_calls"] > 0
        assert val_res["llm_summary"]["device_real_calls"] > 0
        assert val_res["llm_summary"]["mock_responses"] == 0
        assert val_res["llm_summary"]["cache_hits"] == 0


def test_5_8_9_10_train_seed_isolation_resume_and_manifest(monkeypatch, tmp_path):
    """5, 8, 9, 10. Full real-mode CLI: isolated seed dirs, resume from trainer_state_last.pt, valid manifest without secrets."""
    pytest.importorskip("torch")
    from experiments import train_ppo_acds as train_cli

    secret = "nvapi-SUPER-SECRET-TOKEN-999"
    monkeypatch.setenv("NVIDIA_API_KEY", secret)
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")

    with patch.object(workers_mod, "run_mock_episode", side_effect=AssertionError("Mock runner called in real mode!")), \
         patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True), \
         patch.object(train_cli, "ROOT", tmp_path):
        # Seed 42: run iteration 1 of 2-iter target in default checkpoints/ppo_real/seed_42
        argv1 = [
            "train_ppo_acds.py",
            "--real-llm",
            "--seed", "42",
            "--workers", "1",
            "--bc-seeds", "1",
            "--val-seeds-count", "1",
            "--iterations", "2",
            "--iterations-per-run", "1",
            "--episodes-per-iter", "3",
            "--eval-interval", "1",
            "--max-steps", "6",
        ]
        monkeypatch.setattr(sys, "argv", argv1)
        assert train_cli.main() == 0

        seed42_dir = tmp_path / "checkpoints" / "ppo_real" / "seed_42"
        assert (seed42_dir / "acds_policy.pt").exists()
        assert (seed42_dir / "acds_policy.meta.json").exists()
        assert (seed42_dir / "acds_policy_last.pt").exists()
        assert (seed42_dir / "bc_policy.pt").exists()
        assert (seed42_dir / "bc_dataset.npz").exists()
        assert (seed42_dir / "train_log.csv").exists()
        assert (seed42_dir / "trainer_state_last.pt").exists()
        assert (seed42_dir / "real_run_manifest.json").exists()

        # Check Test 10: manifest valid, real counters > 0, no secrets leaked
        manifest_text = (seed42_dir / "real_run_manifest.json").read_text(encoding="utf-8")
        assert secret not in manifest_text
        manifest = json.loads(manifest_text)
        assert manifest["status"] == "VALID"
        assert manifest["real_llm"] is True
        assert manifest["ppo_run_seed"] == 42
        assert manifest["seeds"]["val_seeds"] == [5001]
        c = manifest["llm_verification_counters"]
        assert c["mock_responses"] == 0
        assert c["fallback_responses"] == 0
        assert c["cache_hits"] == 0
        assert c["failed_episodes"] == 0
        assert c["cloud_real_calls"] > 0
        assert c["device_real_calls"] > 0

        # Test 9: resume seed 42 from trainer_state_last.pt up to iteration 2
        argv_resume = [
            "train_ppo_acds.py",
            "--real-llm",
            "--seed", "42",
            "--workers", "1",
            "--bc-seeds", "1",
            "--val-seeds-count", "1",
            "--iterations", "2",
            "--iterations-per-run", "1",
            "--episodes-per-iter", "3",
            "--eval-interval", "1",
            "--max-steps", "6",
            "--resume-from", str(seed42_dir / "trainer_state_last.pt"),
        ]
        monkeypatch.setattr(sys, "argv", argv_resume)
        assert train_cli.main() == 0

        manifest2 = json.loads((seed42_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
        assert manifest2["status"] == "VALID"
        assert manifest2["ppo_settings"]["last_completed_iteration"] == 2
        csv_lines = (seed42_dir / "train_log.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(csv_lines) == 3  # header + iter 1 + iter 2

        # Test 8: seed 43 writes to separate directory without touching seed 42
        argv43 = [
            "train_ppo_acds.py",
            "--real-llm",
            "--seed", "43",
            "--workers", "1",
            "--bc-seeds", "1",
            "--val-seeds-count", "1",
            "--iterations", "1",
            "--episodes-per-iter", "3",
            "--eval-interval", "1",
            "--max-steps", "6",
        ]
        monkeypatch.setattr(sys, "argv", argv43)
        assert train_cli.main() == 0

        seed43_dir = tmp_path / "checkpoints" / "ppo_real" / "seed_43"
        assert seed43_dir.exists()
        assert (seed43_dir / "real_run_manifest.json").exists()
        # Seed 42 manifest untouched
        assert json.loads((seed42_dir / "real_run_manifest.json").read_text(encoding="utf-8"))["ppo_run_seed"] == 42


def test_real_eval_and_verify_scripts(monkeypatch, tmp_path):
    """Verify run_ppo_eval --real and verify_real_llm end-to-end with mocked transport."""
    pytest.importorskip("torch")
    from experiments import run_ppo_eval, verify_real_llm
    from src.config import get_thresholds
    from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic, compute_thresholds_hash, save_checkpoint

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-eval-secret")

    # Test verify_real_llm
    fake_models_resp = MagicMock()
    fake_models_resp.status_code = 200
    fake_models_resp.raise_for_status.return_value = None
    fake_models_resp.json.return_value = {"data": [{"id": "Qwen/Qwen2.5-3B-Instruct"}]}

    with patch.object(CloudLLMClient, "_api_call", return_value=('{"status":"ok"}', 10, 5, 15, True)), \
         patch.object(DeviceLLMClient, "_vllm_call", return_value=('{"status":"ok"}', 10, 5, 15, True)), \
         patch.object(verify_real_llm.httpx, "get", return_value=fake_models_resp):
        c_res = verify_real_llm.verify_cloud_llm()
        d_res = verify_real_llm.verify_device_llm()
        assert c_res["mock_responses"] == 0 and c_res["cloud_api_calls"] == 1
        assert d_res["mock_responses"] == 0 and d_res["device_api_calls"] == 1

    # Save unpromoted checkpoint and verify --real refuses without --allow-unpromoted
    th = get_thresholds()
    ckpt = tmp_path / "acds_policy.pt"
    save_checkpoint(
        ckpt,
        build_actor_critic(),
        RunningNorm(),
        {"thresholds_hash": compute_thresholds_hash(th), "promoted": False, "training_attempt": 1},
    )

    with pytest.raises(PermissionError):
        run_ppo_eval.run_real_eval(
            checkpoint_path=ckpt,
            out_dir=tmp_path,
            seeds=[1],
            max_steps=5,
            allow_unpromoted=False,
        )

    # With allow_unpromoted=True and real providers mocked at transport layer, succeeds and marks valid_real_eval=True
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_fake_vllm_call, autospec=True):
        res = run_ppo_eval.run_real_eval(
            checkpoint_path=ckpt,
            out_dir=tmp_path,
            seeds=[1],
            max_steps=5,
            allow_unpromoted=True,
        )
    assert res["valid_real_eval"] is True
    assert len(res["rows"]) == 3  # 3 scenarios x 1 seed
    saved = json.loads((tmp_path / "ppo_eval_real_results.json").read_text(encoding="utf-8"))
    assert saved["valid_real_eval"] is True
    assert saved["llm_verification_totals"]["mock_responses"] == 0
    assert saved["llm_verification_totals"]["cache_hits"] == 0
    assert saved["llm_verification_totals"]["cloud_real_calls"] > 0
    assert saved["llm_verification_totals"]["device_real_calls"] > 0
    assert saved["status"] == "VALID"
    assert saved["accepted_real_eval"] is True


def test_parse_fallback_policy_and_attribution(monkeypatch, tmp_path):
    """Verify strict 0.0 default, REAL_WITH_PARSE_FALLBACKS status, structured denominator, and UAV attribution."""
    pytest.importorskip("torch")
    from experiments import run_ppo_eval, train_ppo_acds
    from src.rl.real_runner import compute_fallback_rates, compute_real_run_status

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-fallback-test")

    # Verify CLI parser defaults cleanly without launching training
    train_parser = train_ppo_acds.build_arg_parser()
    train_defaults = train_parser.parse_args([])
    assert train_defaults.real_llm is False
    assert train_defaults.max_fallback_rate == 0.0

    eval_parser = run_ppo_eval.build_arg_parser()
    eval_defaults = eval_parser.parse_args([])
    assert eval_defaults.real is False
    assert eval_defaults.max_fallback_rate == 0.0

    # Unit check on compute_fallback_rates & compute_real_run_status
    counters = {
        "mock_responses": 0,
        "fallback_responses": 1,
        "structured_requests": 2,
        "cloud_real_calls": 2,
        "device_real_calls": 10,
        "cache_hits": 0,
        "failed_episodes": 0,
    }
    struct_rate, dev_rate = compute_fallback_rates(counters)
    assert struct_rate == pytest.approx(0.5)
    assert dev_rate == pytest.approx(0.1)
    assert struct_rate != dev_rate
    assert compute_real_run_status(counters, real_llm=True, max_fallback_rate=0.0) == "INVALID"
    assert compute_real_run_status(counters, real_llm=True, max_fallback_rate=0.50) == "REAL_WITH_PARSE_FALLBACKS"
    assert compute_real_run_status(counters, real_llm=True, max_fallback_rate=0.49) == "INVALID"

    clean_counters = dict(counters, fallback_responses=0)
    assert compute_real_run_status(clean_counters, real_llm=True, max_fallback_rate=0.10) == "VALID"

    # Simulate live provider returning unparseable text ONLY on decompose (triggers parse fallback),
    # while coalition/local planning calls return valid JSON -> fallback_rate > 0, < device_real_calls.
    def _vllm_with_one_decompose_fallback(self, prompt: str) -> tuple[str, int, int, int, bool]:
        pl = prompt.lower()
        if "decompose" in pl or "task decomposer" in pl:
            return ("NOT VALID JSON AT ALL", 25, 12, 37, True)
        return _fake_vllm_call(self, prompt)

    # Strict default (max_fallback_rate=0.0) must fail directly on retry exhaustion via ExperimentFailed (no heuristic fallback)
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_vllm_with_one_decompose_fallback, autospec=True):
        with pytest.raises(ExperimentFailed) as exc_info:
            run_real_episode(
                config_name="A5",
                scenario="logistics",
                seed=5001,
                max_steps=20,
                max_fallback_rate=0.0,
            )
    assert exc_info.value.report.domain == "uav"
    assert exc_info.value.report.operation == "decompose"
    assert exc_info.value.report.retry_count == 2
    assert "NOT VALID JSON AT ALL" in (exc_info.value.report.response_preview or "")

    # Bounded opt-in threshold accepts the run as REAL_WITH_PARSE_FALLBACKS (never VALID)
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_vllm_with_one_decompose_fallback, autospec=True):
        ep = run_real_episode(
            config_name="A5",
            scenario="logistics",
            seed=5001,
            max_steps=20,
            max_fallback_rate=0.60,
        )

    v = ep["llm_verification"]
    assert v["status"] == "REAL_WITH_PARSE_FALLBACKS"
    assert v["is_valid"] is False
    assert v["is_accepted"] is True
    assert v["contaminated_by_fallbacks"] is True
    assert v["fallback_responses"] > 0
    assert v["structured_requests"] >= v["fallback_responses"]
    assert v["device_real_calls"] > v["structured_requests"]
    assert v["fallback_rate"] == pytest.approx(v["fallback_responses"] / v["structured_requests"])
    assert v["fallback_rate_vs_device_calls"] == pytest.approx(v["fallback_responses"] / v["device_real_calls"])
    assert v["fallback_rate"] > v["fallback_rate_vs_device_calls"]
    assert v["operation_fallbacks"].get("decompose", 0) == v["decompose_fallbacks"]
    # Decentralized global decompose & form_coalitions route through first registered domain ("uav"),
    # while post-switch reallocate_remaining attributes to the coalition's leader domain (e.g. "robot").
    assert "uav" in v["domain_breakdown"]
    assert v["domain_breakdown"]["uav"]["decompose_fallbacks"] == v["decompose_fallbacks"]
    assert v["domain_breakdown"]["uav"]["structured_requests"] >= (
        v["decompose_requests"] + v["form_coalitions_requests"]
    )
    assert sum(d["structured_requests"] for d in v["domain_breakdown"].values()) == v["structured_requests"]
    assert v["structured_requests"] == (
        v["decompose_requests"] + v["form_coalitions_requests"] + v["reallocate_requests"]
    )
    assert v["reallocate_requests"] >= 1
    assert v["domain_breakdown"]["robot"]["reallocate_requests"] == v["reallocate_requests"]

    # End-to-end bounded train_ppo_acds run produces manifest with REAL_WITH_PARSE_FALLBACKS
    argv = [
        "train_ppo_acds.py",
        "--real-llm",
        "--max-fallback-rate", "0.60",
        "--seed", "42",
        "--workers", "1",
        "--bc-seeds", "1",
        "--val-seeds-count", "1",
        "--iterations", "1",
        "--episodes-per-iter", "3",
        "--eval-interval", "1",
        "--max-steps", "20",
    ]
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_vllm_with_one_decompose_fallback, autospec=True), \
         patch.object(train_ppo_acds, "ROOT", tmp_path):
        monkeypatch.setattr(sys, "argv", argv)
        rc = train_ppo_acds.main()
    assert rc == 0

    seed42_dir = tmp_path / "checkpoints" / "ppo_real" / "seed_42"
    manifest = json.loads((seed42_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "REAL_WITH_PARSE_FALLBACKS"
    assert manifest["contaminated_by_fallbacks"] is True
    assert manifest["max_fallback_rate"] == pytest.approx(0.60)
    assert manifest["provider_vs_fallback_summary"]["heuristic_fallback_outputs"] > 0
    assert manifest["provider_vs_fallback_summary"]["contaminated_episodes"] > 0
    assert "uav" in manifest["llm_verification_counters"]["domain_breakdown"]

    # Verify run_ppo_eval --real surfaces status & flags consistently
    ckpt = seed42_dir / "acds_policy.pt"
    with patch.object(CloudLLMClient, "_api_call", side_effect=_fake_cloud_api), \
         patch.object(DeviceLLMClient, "_vllm_call", side_effect=_vllm_with_one_decompose_fallback, autospec=True):
        eval_res = run_ppo_eval.run_real_eval(
            checkpoint_path=ckpt,
            out_dir=seed42_dir,
            seeds=[1],
            max_steps=20,
            allow_unpromoted=True,
            max_fallback_rate=0.60,
        )
    assert eval_res["status"] == "REAL_WITH_PARSE_FALLBACKS"
    assert eval_res["valid_real_eval"] is False
    assert eval_res["accepted_real_eval"] is True


def test_nvidia_reasoning_control_token_override_and_empty_retries(monkeypatch, capsys, tmp_path):
    """NVIDIA API requests disable thinking, override 256 token cap with 1024, retry empty responses & log diagnostics cleanly."""
    import dataclasses
    from types import SimpleNamespace
    from src.config import get_llm_config, get_thresholds

    secret = "nvapi-SUPER-SECRET-SHOULD-NOT-LEAK"
    monkeypatch.setenv("NVIDIA_API_KEY", secret)

    llm_cfg = dict(get_llm_config())
    llm_cfg["cache_dir"] = str(tmp_path / "cache")
    th = get_thresholds()
    rc = dataclasses.replace(CONFIGS["A5"], cache_responses=False).to_run_config(
        llm_cfg=llm_cfg, thresholds=th, scenario="logistics", seed=1
    )
    assert rc.max_completion_tokens == 256  # unrelated RL threshold preserved

    client = CloudLLMClient(
        config={
            **llm_cfg,
            "use_mock": False,
            "cache_responses": False,
            "cloud": {
                **llm_cfg["cloud"],
                "provider": "nvidia",
                "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
                "max_tokens": 1024,
                "enable_thinking": False,
                "override_constrained_max_tokens": True,
            },
        },
        run_config=rc,
        max_retries=3,
        backoff_base=0.0,
    )
    client.set_step(0)
    client.configure_experiment_context("logistics", "A5", "oscillatory", 1670)

    seen_kwargs: list[dict] = []

    def _make_resp(content, finish_reason="stop", reasoning=None, p_tok=50, c_tok=256):
        msg = SimpleNamespace(content=content, reasoning_content=reasoning)
        choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
        usage = SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=p_tok + c_tok)
        return SimpleNamespace(choices=[choice], usage=usage)

    # 1. Empty responses with reasoning_content trigger retries (never substitute reasoning as answer), then 3rd succeeds
    responses = [
        _make_resp(None, finish_reason="length", reasoning='{"assignments":{"T_0":["uav_0"]}}', c_tok=1024),
        _make_resp("", finish_reason="length", reasoning="thinking...", c_tok=1024),
        _make_resp('{"assignments": {"T_0": ["uav_0"]}}', finish_reason="stop", c_tok=20),
    ]

    fake_openai_client = MagicMock()

    def _create(**kwargs):
        seen_kwargs.append(dict(kwargs))
        return responses[len(seen_kwargs) - 1]

    fake_openai_client.chat.completions.create.side_effect = _create
    client._client = fake_openai_client
    client._client_provider = "nvidia"

    out = client.complete("Decompose tasks", caller="decompose")
    assert out == '{"assignments": {"T_0": ["uav_0"]}}'
    assert len(seen_kwargs) == 3
    assert seen_kwargs[0]["max_tokens"] == 1024  # provider override beat thresholds 256!
    assert seen_kwargs[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert client.usage.cloud_network_calls == 3
    assert client.usage.cloud_failed_attempts == 2
    assert client.usage.retried_calls == 1
    assert client.usage.cloud_api_calls == 1

    # 2. All 3 attempts returning empty content exhausts retries with accurate counts & diagnostics
    fail_client = CloudLLMClient(
        config=dict(client.config),
        run_config=rc,
        max_retries=3,
        backoff_base=0.0,
    )
    fail_client.set_step(0)
    fail_client.configure_experiment_context("logistics", "A5", "oscillatory", 1670)
    fake_fail_openai = MagicMock()
    fake_fail_openai.chat.completions.create.return_value = _make_resp(
        "", finish_reason="length", reasoning="cut off thinking", p_tok=120, c_tok=1024
    )
    fail_client._client = fake_fail_openai
    fail_client._client_provider = "nvidia"

    capsys.readouterr()
    with pytest.raises(ExperimentFailed) as exc_info:
        fail_client.complete("Decompose tasks", caller="decompose")

    stdout = capsys.readouterr().out
    assert secret not in stdout
    rep = exc_info.value.report
    assert rep.actual_attempts == 3
    assert rep.retry_count == 2  # 3 actual attempts = 1 initial + 2 retries
    assert rep.failure_reason == "EmptyCloudResponseTruncated"
    assert fail_client.usage.cloud_network_calls == 3
    assert fail_client.usage.cloud_failed_attempts == 3
    diag = rep.cloud_diagnostics
    assert diag["provider"] == "nvidia"
    assert diag["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert diag["effective_max_tokens"] == 1024
    assert diag["finish_reason"] == "length"
    assert diag["prompt_tokens"] == 120
    assert diag["completion_tokens"] == 1024
    assert diag["empty_visible_content"] is True
    assert diag["has_reasoning_content"] is True

