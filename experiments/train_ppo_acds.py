#!/usr/bin/env python3
"""Train PPO-ACDS switching policy (BC warm-start + PPO-Clip fine-tuning).

Supports both isolated mock mode (unit tests / mock baselines) and strict
real-LLM mode (`--real-llm`) with resumable checkpoints and provenance manifests.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_thresholds
from src.rl.ppo_acds.bc import (
    aggregate_llm_verifications,
    collect_bc_dataset,
    evaluate_policy_vs_rule,
    train_bc,
)
from src.rl.ppo_acds.buffer import RolloutBatch
from src.rl.ppo_acds.policy import (
    RunningNorm,
    compute_thresholds_hash,
    load_checkpoint,
    save_checkpoint,
)
from src.rl.ppo_acds.ppo import PPOHyperparams, ppo_update
from src.rl.ppo_acds.seeds import (
    SCENARIOS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    assert_valid_train_val_seeds,
)
from src.rl.ppo_acds.workers import create_worker_pool, model_to_numpy_state, run_tasks
from src.rl.real_runner import (
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_CLOUD_PROVIDER,
    DEFAULT_DEVICE_MODEL,
    DEFAULT_DEVICE_PROVIDER,
    DEFAULT_VLLM_BASE_URL,
    validate_real_llm_env,
)


def _git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _next_attempt(out_dir: Path) -> int:
    meta_p = out_dir / "acds_policy.meta.json"
    if not meta_p.exists():
        return 1
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        return int(meta.get("training_attempt", 0)) + 1
    except Exception:
        return 1


def _empty_llm_counters() -> dict[str, int]:
    return {
        "episodes": 0,
        "cloud_real_calls": 0,
        "device_real_calls": 0,
        "cloud_network_calls": 0,
        "cloud_failed_attempts": 0,
        "cloud_measured_tokens": 0,
        "cloud_estimated_tokens": 0,
        "device_measured_tokens": 0,
        "device_estimated_tokens": 0,
        "mock_responses": 0,
        "fallback_responses": 0,
        "provider_failures": 0,
        "cache_hits": 0,
        "experience_reuse_hits": 0,
        "failed_episodes": 0,
    }


def _merge_llm_counters(dst: dict[str, int], src: dict[str, Any]) -> None:
    for k in (
        "episodes",
        "cloud_real_calls",
        "device_real_calls",
        "cloud_network_calls",
        "cloud_failed_attempts",
        "cloud_measured_tokens",
        "cloud_estimated_tokens",
        "device_measured_tokens",
        "device_estimated_tokens",
        "mock_responses",
        "fallback_responses",
        "provider_failures",
        "cache_hits",
        "experience_reuse_hits",
    ):
        dst[k] = dst.get(k, 0) + int(src.get(k, 0))


def _record_episode_logs(
    episode_logs: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    stage: str,
    iteration: int,
) -> None:
    for r in results:
        m = r["metrics"]
        v = r.get("llm_verification") or {}
        traj = r.get("trajectory") or []
        ep_ret = sum(float(s["reward"]) for s in traj) if traj else None
        rec = {
            "stage": stage,
            "iteration": int(iteration),
            "config": m.get("config"),
            "scenario": m.get("scenario"),
            "seed": int(m.get("seed", 0)),
            "steps": int(m.get("steps", 0)),
            "success_rate": float(m.get("success_rate", 0.0)),
            "episode_return": round(ep_ret, 5) if ep_ret is not None else None,
            "cloud_provider": v.get("cloud_provider", ""),
            "cloud_model": v.get("cloud_model", ""),
            "device_provider": v.get("device_provider", ""),
            "device_model": v.get("device_model", ""),
            "cloud_real_calls": int(v.get("cloud_real_calls", 0)),
            "device_real_calls": int(v.get("device_real_calls", 0)),
            "cloud_measured_tokens": int(v.get("cloud_measured_tokens", 0)),
            "cloud_estimated_tokens": int(v.get("cloud_estimated_tokens", 0)),
            "device_measured_tokens": int(v.get("device_measured_tokens", 0)),
            "device_estimated_tokens": int(v.get("device_estimated_tokens", 0)),
            "cache_hits": int(v.get("cache_hits", 0)),
            "cloud_failed_attempts": int(v.get("cloud_failed_attempts", 0)),
            "mock_responses": int(v.get("mock_responses", 0)),
            "fallback_responses": int(v.get("fallback_responses", 0)),
            "provider_failures": int(v.get("provider_failures", 0)),
        }
        episode_logs.append(rec)
        if v:
            print(
                f"  [REAL-EP {stage} it={iteration}] {rec['scenario']} seed={rec['seed']} "
                f"succ={rec['success_rate']:.2f}% cloud_calls={rec['cloud_real_calls']} "
                f"dev_calls={rec['device_real_calls']} mock={rec['mock_responses']} "
                f"fallback={rec['fallback_responses']} cache={rec['cache_hits']}"
            )


def _compute_real_status(counters: dict[str, int], *, real_llm: bool) -> str:
    if not real_llm:
        return "MOCK"
    ok = (
        counters.get("mock_responses", 0) == 0
        and counters.get("fallback_responses", 0) == 0
        and counters.get("cache_hits", 0) == 0
        and counters.get("provider_failures", 0) == 0
        and counters.get("failed_episodes", 0) == 0
        and counters.get("cloud_real_calls", 0) > 0
        and counters.get("device_real_calls", 0) > 0
    )
    return "VALID" if ok else "INVALID"


def _software_hardware_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info


def _write_manifest(
    *,
    out_dir: Path,
    args: argparse.Namespace,
    hp: PPOHyperparams,
    real_llm_config: dict[str, Any],
    bc_train_seeds: list[int],
    val_seeds: list[int],
    ppo_train_seeds_used: list[int],
    best_iter: int,
    best_val_summary: dict[str, Any],
    log_rows: list[dict[str, Any]],
    episode_logs: list[dict[str, Any]],
    llm_counters: dict[str, int],
    last_iteration: int,
    failure_info: str | None = None,
) -> Path:
    status = _compute_real_status(llm_counters, real_llm=bool(args.real_llm))
    if failure_info is not None and args.real_llm:
        status = "INVALID"

    # Never store API credentials in any artifact
    safe_provider_cfg = {
        "cloud_provider": real_llm_config.get("cloud_provider", DEFAULT_CLOUD_PROVIDER),
        "cloud_model": real_llm_config.get("cloud_model", DEFAULT_CLOUD_MODEL),
        "cloud_base_url": real_llm_config.get("cloud_base_url", DEFAULT_CLOUD_BASE_URL),
        "device_provider": real_llm_config.get("device_provider", DEFAULT_DEVICE_PROVIDER),
        "device_model": real_llm_config.get("device_model", DEFAULT_DEVICE_MODEL),
        "vllm_base_url": real_llm_config.get("vllm_base_url", DEFAULT_VLLM_BASE_URL),
        "strict_no_cache_no_reuse": bool(args.real_llm),
    }
    manifest = {
        "status": status,
        "failure_info": failure_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ppo_run_seed": int(args.seed),
        "real_llm": bool(args.real_llm),
        "bc_settings": {
            "bc_seeds_per_scenario": int(args.bc_seeds),
            "bc_train_seeds": [int(s) for s in bc_train_seeds],
            "scenarios": list(SCENARIOS),
            "gamma": hp.gamma,
        },
        "ppo_settings": {
            "iterations": int(args.iterations),
            "episodes_per_iter": int(args.episodes_per_iter),
            "eval_interval": int(args.eval_interval),
            "max_steps": int(args.max_steps),
            "workers": int(args.workers),
            "last_completed_iteration": int(last_iteration),
        },
        "seeds": {
            "bc_train_seeds": [int(s) for s in bc_train_seeds],
            "val_seeds": [int(s) for s in val_seeds],
            "ppo_train_seeds_used": [int(s) for s in ppo_train_seeds_used],
        },
        "provider_config": safe_provider_cfg,
        "hardware_software": _software_hardware_info(),
        "hyperparameters": {
            "gamma": hp.gamma,
            "gae_lambda": hp.gae_lambda,
            "clip_eps": hp.clip_eps,
            "lr": hp.lr,
            "entropy_coef_start": hp.entropy_coef_start,
            "entropy_coef_end": hp.entropy_coef_end,
            "value_coef": hp.value_coef,
            "max_grad_norm": hp.max_grad_norm,
            "epochs": hp.epochs,
            "minibatch_size": hp.minibatch_size,
            "target_kl": hp.target_kl,
            "kl_ref_coef": hp.kl_ref_coef,
            "hidden_dim": hp.hidden_dim,
        },
        "training_metrics": {
            "best_iteration": int(best_iter),
            "best_val_summary": best_val_summary,
            "latest_iteration_row": log_rows[-1] if log_rows else None,
        },
        "llm_verification_counters": dict(llm_counters),
        "episode_logs": episode_logs,
        "git_hash": _git_hash(),
        "checkpoints": {
            "best_policy": str(out_dir / "acds_policy.pt"),
            "best_meta": str(out_dir / "acds_policy.meta.json"),
            "last_policy": str(out_dir / "acds_policy_last.pt"),
            "last_meta": str(out_dir / "acds_policy_last.meta.json"),
            "bc_policy": str(out_dir / "bc_policy.pt"),
            "bc_meta": str(out_dir / "bc_policy.meta.json"),
            "bc_dataset": str(out_dir / "bc_dataset.npz"),
            "train_log_csv": str(out_dir / "train_log.csv"),
            "trainer_state_last": str(out_dir / "trainer_state_last.pt"),
            "manifest": str(out_dir / "real_run_manifest.json"),
        },
    }
    manifest_path = out_dir / "real_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _write_csv(log_csv_path: Path, fieldnames: list[str], log_rows: list[dict[str, Any]]) -> None:
    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO-ACDS switching policy.")
    parser.add_argument("--stage", choices=["collect_bc", "bc", "ppo", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--episodes-per-iter", type=int, default=24)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--bc-seeds", type=int, default=35, help="Training seeds per scenario for BC.")
    parser.add_argument(
        "--val-seeds-count",
        type=int,
        default=len(VAL_SEEDS),
        help="Use first N seeds from VAL_SEEDS (5001-5030).",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--kl-ref-coef", type=float, default=None, help="Override ppo.algo.kl_ref_coef.")
    parser.add_argument("--lr", type=float, default=None, help="Override ppo.algo.lr.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to trainer_state_last.pt.")

    # Real-LLM controls
    parser.add_argument("--real-llm", action="store_true", help="Use real NVIDIA + vLLM inference.")
    parser.add_argument("--cloud-provider", default=DEFAULT_CLOUD_PROVIDER)
    parser.add_argument("--cloud-model", default=DEFAULT_CLOUD_MODEL)
    parser.add_argument("--cloud-base-url", default=DEFAULT_CLOUD_BASE_URL)
    parser.add_argument("--device-provider", default=DEFAULT_DEVICE_PROVIDER)
    parser.add_argument("--device-model", default=DEFAULT_DEVICE_MODEL)
    parser.add_argument(
        "--vllm-base-url",
        default=os.environ.get("VLLM_BASE_URL", DEFAULT_VLLM_BASE_URL),
    )
    args = parser.parse_args()

    import torch

    if args.val_seeds_count < 1 or args.val_seeds_count > len(VAL_SEEDS):
        raise ValueError(f"--val-seeds-count must be in [1, {len(VAL_SEEDS)}], got {args.val_seeds_count}")

    if args.out is not None:
        out_dir = args.out
    elif args.resume_from is not None:
        out_dir = args.resume_from.parent
    elif args.real_llm:
        out_dir = ROOT / "checkpoints" / "ppo_real" / f"seed_{args.seed}"
    else:
        out_dir = ROOT / "checkpoints" / "ppo"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_llm_config: dict[str, Any] = {}
    if args.real_llm:
        validate_real_llm_env(
            cloud_provider=args.cloud_provider,
            device_provider=args.device_provider,
        )
        real_llm_config = {
            "cloud_provider": args.cloud_provider,
            "cloud_model": args.cloud_model,
            "cloud_base_url": args.cloud_base_url,
            "device_provider": args.device_provider,
            "device_model": args.device_model,
            "vllm_base_url": args.vllm_base_url,
        }

    th = get_thresholds()
    hp = PPOHyperparams.from_thresholds(th)
    if args.kl_ref_coef is not None:
        hp.kl_ref_coef = float(args.kl_ref_coef)
    if args.lr is not None:
        hp.lr = float(args.lr)
    th_hash = compute_thresholds_hash(th)

    bc_data_path = out_dir / "bc_dataset.npz"
    bc_ckpt_path = out_dir / "bc_policy.pt"
    final_ckpt_path = out_dir / "acds_policy.pt"
    last_ckpt_path = out_dir / "acds_policy_last.pt"
    trainer_state_path = out_dir / "trainer_state_last.pt"
    log_csv_path = out_dir / "train_log.csv"

    val_seeds = list(VAL_SEEDS[: args.val_seeds_count])
    assert_valid_train_val_seeds(val_seeds, label="validation")
    train_bc_seeds = list(TRAIN_SEEDS[: args.bc_seeds])
    assert_valid_train_val_seeds(train_bc_seeds, label="bc_collect")

    llm_counters = _empty_llm_counters()
    episode_logs: list[dict[str, Any]] = []
    ppo_train_seeds_used: list[int] = []
    log_rows: list[dict[str, Any]] = []
    best_iter = 0
    best_val_summary: dict[str, Any] = {}
    last_completed_iter = 0

    resuming = args.resume_from is not None
    if resuming and not args.resume_from.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")

    try:
        if not resuming and args.stage in ("collect_bc", "all"):
            print(
                f"[BC-COLLECT] Collecting rule rollouts ({len(train_bc_seeds)} seeds x 3 scenarios, "
                f"workers={args.workers}, real_llm={args.real_llm})..."
            )
            dataset = collect_bc_dataset(
                seeds=train_bc_seeds,
                scenarios=SCENARIOS,
                thresholds=th,
                workers=args.workers,
                gamma=hp.gamma,
                max_steps=args.max_steps,
                real_llm=args.real_llm,
                real_llm_config=real_llm_config,
            )
            _merge_llm_counters(llm_counters, dataset.get("llm_summary", {}))
            if args.real_llm:
                for v in dataset.get("llm_verifications", []):
                    episode_logs.append({"stage": "collect_bc", "iteration": 0, **v})
            np.savez_compressed(
                bc_data_path,
                obs=dataset["obs"],
                rule_actions=dataset["rule_actions"],
                ppo_mask=dataset["ppo_mask"],
                mc_returns=dataset["mc_returns"],
            )
            print(
                f"[BC-COLLECT] Saved {len(dataset['obs'])} steps "
                f"({int(dataset['ppo_mask'].sum())} in PPO zone) to {bc_data_path}"
            )

        if not resuming and args.stage in ("bc", "all"):
            if not bc_data_path.exists():
                raise FileNotFoundError(f"Missing BC dataset at {bc_data_path}; run --stage collect_bc first.")
            npz = np.load(bc_data_path)
            dataset = {
                "obs": npz["obs"],
                "rule_actions": npz["rule_actions"],
                "ppo_mask": npz["ppo_mask"],
                "mc_returns": npz["mc_returns"],
            }
            print("[BC] Training behavior-cloned warm-start actor + MC critic...")
            model, norm, bc_stats = train_bc(
                dataset,
                hidden_dim=hp.hidden_dim,
                seed=args.seed,
            )
            print(
                f"[BC] Train PPO-zone agreement={bc_stats['bc_train_agreement']:.4f}, "
                f"actor_loss={bc_stats['bc_actor_loss']:.4f}, critic_loss={bc_stats['bc_critic_loss']:.4f}"
            )
            bc_meta = {
                "stage": "bc",
                "real_llm": bool(args.real_llm),
                "hidden_dim": hp.hidden_dim,
                "thresholds_hash": th_hash,
                "bc_stats": bc_stats,
                "train_seeds_range": [int(TRAIN_SEEDS[0]), int(TRAIN_SEEDS[-1])],
                "val_seeds": [int(s) for s in val_seeds],
                "git_hash": _git_hash(),
                "promoted": False,
            }
            save_checkpoint(bc_ckpt_path, model, norm, bc_meta)

            print(
                f"[BC-VAL] Evaluating BC checkpoint on validation seeds {val_seeds[0]}-{val_seeds[-1]} "
                f"(real_llm={args.real_llm})..."
            )
            val_res = evaluate_policy_vs_rule(
                model=model,
                norm=norm,
                seeds=val_seeds,
                scenarios=SCENARIOS,
                thresholds=th,
                workers=args.workers,
                hidden_dim=hp.hidden_dim,
                max_steps=args.max_steps,
                checkpoint_id="bc_val",
                real_llm=args.real_llm,
                real_llm_config=real_llm_config,
            )
            _merge_llm_counters(llm_counters, val_res.get("llm_summary", {}))
            if args.real_llm:
                _record_episode_logs(episode_logs, val_res["ppo_records"], stage="bc_val_a6", iteration=0)
                _record_episode_logs(episode_logs, val_res["rule_records"], stage="bc_val_a5", iteration=0)
            for sc in SCENARIOS:
                r = val_res["by_scenario"][sc]
                print(
                    f"  {sc:14s}: BC={r['ppo_success']:6.2f}% vs Rule={r['rule_success']:6.2f}% "
                    f"(Δ={r['delta_pp']:+.2f} pp)"
                )
            print(
                f"[BC-VAL] Overall val agreement={val_res['mean_agreement']:.4f}, "
                f"overrides={val_res['total_overrides']}, fallbacks={val_res['total_fallbacks']}"
            )

        if resuming or args.stage in ("ppo", "all"):
            fieldnames = [
                "iteration",
                "mean_return",
                "logistics_success",
                "inspection_success",
                "search_rescue_success",
                "mean_success",
                "mean_switches",
                "mean_cloud_calls",
                "override_rate",
                "approx_kl",
                "kl_ref",
                "entropy",
                "clip_fraction",
                "explained_variance",
                "lr",
                "val_success",
                "val_delta_pp",
            ]

            if resuming:
                state = torch.load(args.resume_from, map_location="cpu", weights_only=False)
                if bool(state.get("real_llm", False)) != bool(args.real_llm):
                    raise ValueError(
                        f"Resume mode mismatch: checkpoint real_llm={state.get('real_llm')}, CLI real_llm={args.real_llm}"
                    )
                model, norm, _ = load_checkpoint(
                    bc_ckpt_path if bc_ckpt_path.exists() else final_ckpt_path,
                    allow_unpromoted=True,
                    expected_thresholds_hash=th_hash,
                )
                model.load_state_dict(state["model_state_dict"])
                ref_model = copy.deepcopy(model)
                ref_model.load_state_dict(state["ref_model_state_dict"])
                ref_model.eval()
                for p in ref_model.parameters():
                    p.requires_grad_(False)
                norm = RunningNorm.from_state_dict(state["norm_state"])
                ref_norm = RunningNorm.from_state_dict(state["ref_norm_state"])

                attempt = int(state["attempt"])
                optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, eps=1e-5)
                optimizer.load_state_dict(state["optimizer_state_dict"])

                sample_rng = np.random.Generator(np.random.PCG64())
                sample_rng.bit_generator.state = state["sample_rng_state"]
                update_rng = np.random.Generator(np.random.PCG64())
                update_rng.bit_generator.state = state["update_rng_state"]

                best_score = state["best_score"]
                best_model_state = state["best_model_state"]
                best_norm_state = state["best_norm_state"]
                best_iter = int(state["best_iter"])
                best_val_summary = state["best_val_summary"]
                cached_rule_val = state["cached_rule_val"]
                log_rows = list(state["log_rows"])
                episode_logs = list(state.get("episode_logs", []))
                llm_counters = dict(state.get("llm_counters", _empty_llm_counters()))
                ppo_train_seeds_used = list(state.get("ppo_train_seeds_used", []))
                start_iter = int(state["iteration"]) + 1
                last_completed_iter = int(state["iteration"])
                print(f"[RESUME] Loaded trainer state from {args.resume_from} at iteration {last_completed_iter}; resuming from iteration {start_iter}.")
            else:
                model, norm, _ = load_checkpoint(
                    bc_ckpt_path, allow_unpromoted=True, expected_thresholds_hash=th_hash
                )
                ref_model = copy.deepcopy(model)
                ref_model.eval()
                for p in ref_model.parameters():
                    p.requires_grad_(False)
                ref_norm = RunningNorm.from_state_dict(norm.state_dict())

                attempt = _next_attempt(out_dir)
                optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, eps=1e-5)

                sample_rng = np.random.Generator(np.random.PCG64(args.seed + attempt * 1000))
                update_rng = np.random.Generator(np.random.PCG64(args.seed + attempt * 2000))
                cached_rule_val = None
                start_iter = 1

            pool = create_worker_pool(args.workers)
            try:
                if not resuming:
                    init_val = evaluate_policy_vs_rule(
                        model=model,
                        norm=norm,
                        seeds=val_seeds,
                        scenarios=SCENARIOS,
                        thresholds=th,
                        workers=args.workers,
                        pool=pool,
                        hidden_dim=hp.hidden_dim,
                        max_steps=args.max_steps,
                        checkpoint_id=f"attempt_{attempt}_init",
                        real_llm=args.real_llm,
                        real_llm_config=real_llm_config,
                    )
                    _merge_llm_counters(llm_counters, init_val.get("llm_summary", {}))
                    if args.real_llm:
                        _record_episode_logs(episode_logs, init_val["ppo_records"], stage="ppo_init_val_a6", iteration=0)
                        _record_episode_logs(episode_logs, init_val["rule_records"], stage="ppo_init_val_a5", iteration=0)
                    cached_rule_val = init_val["rule_records"]
                    best_score = (
                        init_val["mean_ppo_success"],
                        -init_val["mean_ppo_cloud_calls"],
                        -init_val["mean_ppo_switches"],
                    )
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_norm_state = norm.state_dict()
                    best_iter = 0
                    best_val_summary = {
                        "mean_ppo_success": init_val["mean_ppo_success"],
                        "mean_rule_success": init_val["mean_rule_success"],
                        "mean_delta_pp": init_val["mean_delta_pp"],
                        "mean_ppo_cloud_calls": init_val["mean_ppo_cloud_calls"],
                        "mean_ppo_switches": init_val["mean_ppo_switches"],
                        "by_scenario": init_val["by_scenario"],
                    }
                    print(
                        f"[PPO] Attempt {attempt} init val: success={init_val['mean_ppo_success']:.2f}% "
                        f"(rule={init_val['mean_rule_success']:.2f}%), "
                        f"cloud={init_val['mean_ppo_cloud_calls']:.2f}, sw={init_val['mean_ppo_switches']:.2f}"
                    )

                for it in range(start_iter, args.iterations + 1):
                    frac = 1.0 - float(it - 1) / float(max(1, args.iterations))
                    cur_lr = hp.lr * frac
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    cur_ent = hp.entropy_coef_end + (hp.entropy_coef_start - hp.entropy_coef_end) * frac

                    ep_seeds = sample_rng.choice(TRAIN_SEEDS, size=args.episodes_per_iter, replace=True)
                    assert_valid_train_val_seeds(ep_seeds, label=f"ppo_iter_{it}")
                    ppo_train_seeds_used.extend([int(s) for s in ep_seeds])
                    model_np = model_to_numpy_state(model)
                    norm_dict = norm.state_dict()

                    tasks = []
                    for k in range(args.episodes_per_iter):
                        sc = SCENARIOS[k % len(SCENARIOS)]
                        tasks.append(
                            {
                                "task_index": k,
                                "mode_kind": "ppo_train",
                                "scenario": sc,
                                "seed": int(ep_seeds[k]),
                                "max_steps": args.max_steps,
                                "thresholds": th,
                                "model_state": model_np,
                                "norm_state": norm_dict,
                                "hidden_dim": hp.hidden_dim,
                                "gen_seed": int(args.seed * 10000 + attempt * 1000 + it * 100 + k),
                                "checkpoint_id": f"train_it_{it}",
                                "real_llm": bool(args.real_llm),
                                "real_llm_config": real_llm_config,
                            }
                        )

                    results = run_tasks(tasks, workers=args.workers, pool=pool)
                    _merge_llm_counters(llm_counters, aggregate_llm_verifications(results))
                    if args.real_llm:
                        _record_episode_logs(episode_logs, results, stage="ppo_rollout", iteration=it)

                    trajectories = [r["trajectory"] for r in results]
                    batch = RolloutBatch.from_episodes(trajectories, gamma=hp.gamma, gae_lambda=hp.gae_lambda)

                    stats = ppo_update(
                        model=model,
                        ref_model=ref_model,
                        optimizer=optimizer,
                        batch=batch,
                        norm=norm,
                        ref_norm=ref_norm,
                        hp=hp,
                        entropy_coef=cur_ent,
                        rng=update_rng,
                    )

                    ep_returns = [sum(s["reward"] for s in traj) for traj in trajectories]
                    sc_succ = {
                        sc: float(
                            np.mean([r["metrics"]["success_rate"] for r in results if r["metrics"]["scenario"] == sc])
                        )
                        if any(r["metrics"]["scenario"] == sc for r in results)
                        else 0.0
                        for sc in SCENARIOS
                    }
                    mean_succ = float(np.mean([r["metrics"]["success_rate"] for r in results]))
                    mean_sw = float(np.mean([r["metrics"]["switch_count"] for r in results]))
                    mean_cc = float(np.mean([r["metrics"]["cloud_planning_calls"] for r in results]))
                    tot_ppo_z = sum(int(r["diagnostics"].get("ppo_zone_decisions", 0)) for r in results)
                    tot_ovr = sum(int(r["diagnostics"].get("ppo_override_count", 0)) for r in results)
                    ovr_rate = float(tot_ovr) / float(tot_ppo_z) if tot_ppo_z > 0 else 0.0

                    val_succ_str = ""
                    val_delta_str = ""
                    if it % args.eval_interval == 0 or it == args.iterations:
                        val_res = evaluate_policy_vs_rule(
                            model=model,
                            norm=norm,
                            seeds=val_seeds,
                            scenarios=SCENARIOS,
                            thresholds=th,
                            workers=args.workers,
                            pool=pool,
                            cached_rule_records=cached_rule_val,
                            hidden_dim=hp.hidden_dim,
                            max_steps=args.max_steps,
                            checkpoint_id=f"attempt_{attempt}_it_{it}",
                            real_llm=args.real_llm,
                            real_llm_config=real_llm_config,
                        )
                        _merge_llm_counters(llm_counters, val_res.get("llm_summary", {}))
                        if args.real_llm:
                            _record_episode_logs(episode_logs, val_res["ppo_records"], stage="ppo_val_a6", iteration=it)
                        score = (
                            val_res["mean_ppo_success"],
                            -val_res["mean_ppo_cloud_calls"],
                            -val_res["mean_ppo_switches"],
                        )
                        val_succ_str = f"{val_res['mean_ppo_success']:.4f}"
                        val_delta_str = f"{val_res['mean_delta_pp']:+.4f}"
                        if best_score is None or score > best_score:
                            best_score = score
                            best_model_state = copy.deepcopy(model.state_dict())
                            best_norm_state = norm.state_dict()
                            best_iter = it
                            best_val_summary = {
                                "mean_ppo_success": val_res["mean_ppo_success"],
                                "mean_rule_success": val_res["mean_rule_success"],
                                "mean_delta_pp": val_res["mean_delta_pp"],
                                "mean_ppo_cloud_calls": val_res["mean_ppo_cloud_calls"],
                                "mean_ppo_switches": val_res["mean_ppo_switches"],
                                "by_scenario": val_res["by_scenario"],
                            }
                        print(
                            f"[PPO it={it:02d}] ret={np.mean(ep_returns):.3f} succ={mean_succ:.2f}% "
                            f"ovr={ovr_rate:.3f} kl={stats['approx_kl']:.4f} kl_ref={stats['kl_ref']:.4f} "
                            f"val={val_res['mean_ppo_success']:.2f}% (Δ={val_res['mean_delta_pp']:+.2f} pp, best_it={best_iter})"
                        )
                    else:
                        print(
                            f"[PPO it={it:02d}] ret={np.mean(ep_returns):.3f} succ={mean_succ:.2f}% "
                            f"ovr={ovr_rate:.3f} kl={stats['approx_kl']:.4f} ev={stats['explained_variance']:.3f}"
                        )

                    log_rows.append(
                        {
                            "iteration": it,
                            "mean_return": round(float(np.mean(ep_returns)), 5),
                            "logistics_success": round(sc_succ["logistics"], 4),
                            "inspection_success": round(sc_succ["inspection"], 4),
                            "search_rescue_success": round(sc_succ["search_rescue"], 4),
                            "mean_success": round(mean_succ, 4),
                            "mean_switches": round(mean_sw, 4),
                            "mean_cloud_calls": round(mean_cc, 4),
                            "override_rate": round(ovr_rate, 5),
                            "approx_kl": round(stats["approx_kl"], 6),
                            "kl_ref": round(stats["kl_ref"], 6),
                            "entropy": round(stats["entropy"], 5),
                            "clip_fraction": round(stats["clip_fraction"], 5),
                            "explained_variance": round(stats["explained_variance"], 5),
                            "lr": round(cur_lr, 7),
                            "val_success": val_succ_str,
                            "val_delta_pp": val_delta_str,
                        }
                    )
                    last_completed_iter = it

                    # Save per-iteration checkpoints, CSV, manifest, and full resumable trainer state
                    _write_csv(log_csv_path, fieldnames, log_rows)

                    last_meta = {
                        "stage": "ppo_last",
                        "real_llm": bool(args.real_llm),
                        "training_attempt": attempt,
                        "iteration": it,
                        "total_iterations": args.iterations,
                        "hidden_dim": hp.hidden_dim,
                        "thresholds_hash": th_hash,
                        "git_hash": _git_hash(),
                        "promoted": False,
                    }
                    save_checkpoint(last_ckpt_path, model, norm, last_meta)

                    best_model_tmp = copy.deepcopy(model)
                    best_model_tmp.load_state_dict(best_model_state)
                    best_norm_tmp = RunningNorm.from_state_dict(best_norm_state)
                    best_meta = {
                        "stage": "ppo",
                        "real_llm": bool(args.real_llm),
                        "training_attempt": attempt,
                        "best_iteration": best_iter,
                        "total_iterations": args.iterations,
                        "episodes_per_iter": args.episodes_per_iter,
                        "hidden_dim": hp.hidden_dim,
                        "hyperparameters": {
                            "gamma": hp.gamma,
                            "gae_lambda": hp.gae_lambda,
                            "clip_eps": hp.clip_eps,
                            "lr": hp.lr,
                            "entropy_coef_start": hp.entropy_coef_start,
                            "entropy_coef_end": hp.entropy_coef_end,
                            "value_coef": hp.value_coef,
                            "max_grad_norm": hp.max_grad_norm,
                            "epochs": hp.epochs,
                            "minibatch_size": hp.minibatch_size,
                            "target_kl": hp.target_kl,
                            "kl_ref_coef": hp.kl_ref_coef,
                        },
                        "thresholds_hash": th_hash,
                        "train_seeds_range": [int(TRAIN_SEEDS[0]), int(TRAIN_SEEDS[-1])],
                        "val_seeds": [int(s) for s in val_seeds],
                        "val_summary": best_val_summary,
                        "git_hash": _git_hash(),
                        "promoted": False,
                    }
                    save_checkpoint(final_ckpt_path, best_model_tmp, best_norm_tmp, best_meta)

                    trainer_state = {
                        "iteration": it,
                        "attempt": attempt,
                        "seed": int(args.seed),
                        "real_llm": bool(args.real_llm),
                        "model_state_dict": model.state_dict(),
                        "ref_model_state_dict": ref_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "norm_state": norm.state_dict(),
                        "ref_norm_state": ref_norm.state_dict(),
                        "sample_rng_state": sample_rng.bit_generator.state,
                        "update_rng_state": update_rng.bit_generator.state,
                        "best_score": best_score,
                        "best_model_state": best_model_state,
                        "best_norm_state": best_norm_state,
                        "best_iter": best_iter,
                        "best_val_summary": best_val_summary,
                        "cached_rule_val": cached_rule_val,
                        "log_rows": log_rows,
                        "episode_logs": episode_logs,
                        "llm_counters": llm_counters,
                        "ppo_train_seeds_used": ppo_train_seeds_used,
                    }
                    torch.save(trainer_state, trainer_state_path)

                    _write_manifest(
                        out_dir=out_dir,
                        args=args,
                        hp=hp,
                        real_llm_config=real_llm_config,
                        bc_train_seeds=train_bc_seeds,
                        val_seeds=val_seeds,
                        ppo_train_seeds_used=ppo_train_seeds_used,
                        best_iter=best_iter,
                        best_val_summary=best_val_summary,
                        log_rows=log_rows,
                        episode_logs=episode_logs,
                        llm_counters=llm_counters,
                        last_iteration=last_completed_iter,
                    )
            finally:
                if pool is not None:
                    pool.close()
                    pool.join()

            print(f"[PPO] Saved best checkpoint (best_iter={best_iter}, promoted=false) to {final_ckpt_path}")

        manifest_p = _write_manifest(
            out_dir=out_dir,
            args=args,
            hp=hp,
            real_llm_config=real_llm_config,
            bc_train_seeds=train_bc_seeds,
            val_seeds=val_seeds,
            ppo_train_seeds_used=ppo_train_seeds_used,
            best_iter=best_iter,
            best_val_summary=best_val_summary,
            log_rows=log_rows,
            episode_logs=episode_logs,
            llm_counters=llm_counters,
            last_iteration=last_completed_iter,
        )
        if args.real_llm:
            status = _compute_real_status(llm_counters, real_llm=True)
            print(f"[REAL-LLM] Manifest written to {manifest_p} (status={status})")
            if status != "VALID":
                raise RuntimeError(f"Real-LLM run marked INVALID: {llm_counters}")

    except Exception as exc:
        llm_counters["failed_episodes"] = llm_counters.get("failed_episodes", 0) + 1
        _write_manifest(
            out_dir=out_dir,
            args=args,
            hp=hp,
            real_llm_config=real_llm_config,
            bc_train_seeds=train_bc_seeds,
            val_seeds=val_seeds,
            ppo_train_seeds_used=ppo_train_seeds_used,
            best_iter=best_iter,
            best_val_summary=best_val_summary,
            log_rows=log_rows,
            episode_logs=episode_logs,
            llm_counters=llm_counters,
            last_iteration=last_completed_iter,
            failure_info=f"{type(exc).__name__}: {exc}",
        )
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
