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
from src.rl.ppo_acds.features import OBS_DIM
from src.rl.ppo_acds.policy import (
    RunningNorm,
    build_actor_critic,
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
    compute_fallback_rates,
    compute_real_run_status,
    validate_max_fallback_rate,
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


def _empty_llm_counters() -> dict[str, Any]:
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
        "heuristic_fallback_outputs": 0,
        "provider_failures": 0,
        "cache_hits": 0,
        "experience_reuse_hits": 0,
        "structured_requests": 0,
        "structured_provider_successes": 0,
        "structured_retries": 0,
        "structured_failures": 0,
        "decompose_requests": 0,
        "decompose_fallbacks": 0,
        "form_coalitions_requests": 0,
        "form_coalitions_fallbacks": 0,
        "reallocate_requests": 0,
        "reallocate_fallbacks": 0,
        "contaminated_episodes": 0,
        "clean_episodes": 0,
        "fallback_rate": 0.0,
        "fallback_rate_vs_device_calls": 0.0,
        "operation_counts": {},
        "operation_fallbacks": {},
        "structured_failure_events": [],
        "domain_breakdown": {},
        "failed_episodes": 0,
    }


def _merge_llm_counters(dst: dict[str, Any], src: dict[str, Any]) -> None:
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
        "heuristic_fallback_outputs",
        "provider_failures",
        "cache_hits",
        "experience_reuse_hits",
        "structured_requests",
        "structured_provider_successes",
        "structured_retries",
        "structured_failures",
        "decompose_requests",
        "decompose_fallbacks",
        "form_coalitions_requests",
        "form_coalitions_fallbacks",
        "reallocate_requests",
        "reallocate_fallbacks",
        "contaminated_episodes",
        "clean_episodes",
    ):
        dst[k] = dst.get(k, 0) + int(src.get(k, 0))

    ev_list = dst.setdefault("structured_failure_events", [])
    for ev in (src.get("structured_failure_events") or []):
        if len(ev_list) < 100:
            ev_list.append(dict(ev))

    op_counts = dst.setdefault("operation_counts", {})
    for op, cnt in (src.get("operation_counts") or {}).items():
        op_counts[op] = op_counts.get(op, 0) + int(cnt)

    op_fb = dst.setdefault("operation_fallbacks", {})
    for op, cnt in (src.get("operation_fallbacks") or {}).items():
        op_fb[op] = op_fb.get(op, 0) + int(cnt)

    dom_map = dst.setdefault("domain_breakdown", {})
    for dom, d_stats in (src.get("domain_breakdown") or {}).items():
        d_dst = dom_map.setdefault(
            dom,
            {
                "device_api_calls": 0,
                "structured_requests": 0,
                "structured_provider_successes": 0,
                "structured_retries": 0,
                "structured_failures": 0,
                "decompose_requests": 0,
                "decompose_fallbacks": 0,
                "form_coalitions_requests": 0,
                "form_coalitions_fallbacks": 0,
                "reallocate_requests": 0,
                "reallocate_fallbacks": 0,
                "fallback_responses": 0,
                "mock_responses": 0,
                "provider_failures": 0,
                "cache_hits": 0,
                "measured_total_tokens": 0,
                "estimated_total_tokens": 0,
                "operation_counts": {},
                "operation_fallbacks": {},
            },
        )
        for dk in (
            "device_api_calls",
            "structured_requests",
            "structured_provider_successes",
            "structured_retries",
            "structured_failures",
            "decompose_requests",
            "decompose_fallbacks",
            "form_coalitions_requests",
            "form_coalitions_fallbacks",
            "reallocate_requests",
            "reallocate_fallbacks",
            "fallback_responses",
            "mock_responses",
            "provider_failures",
            "cache_hits",
            "measured_total_tokens",
            "estimated_total_tokens",
        ):
            d_dst[dk] = int(d_dst.get(dk, 0)) + int(d_stats.get(dk, 0))
        d_op_counts = d_dst.setdefault("operation_counts", {})
        for op, cnt in (d_stats.get("operation_counts") or {}).items():
            d_op_counts[op] = int(d_op_counts.get(op, 0)) + int(cnt)
        d_op_fb = d_dst.setdefault("operation_fallbacks", {})
        for op, cnt in (d_stats.get("operation_fallbacks") or {}).items():
            d_op_fb[op] = int(d_op_fb.get(op, 0)) + int(cnt)

    p_rate, d_rate = compute_fallback_rates(dst)
    dst["fallback_rate"] = p_rate
    dst["fallback_rate_vs_device_calls"] = d_rate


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
            "status": v.get("status", ""),
            "contaminated_by_fallbacks": bool(v.get("contaminated_by_fallbacks", False)),
            "cloud_provider": v.get("cloud_provider", ""),
            "cloud_model": v.get("cloud_model", ""),
            "device_provider": v.get("device_provider", ""),
            "device_model": v.get("device_model", ""),
            "cloud_real_calls": int(v.get("cloud_real_calls", 0)),
            "device_real_calls": int(v.get("device_real_calls", 0)),
            "structured_requests": int(v.get("structured_requests", 0)),
            "structured_provider_successes": int(v.get("structured_provider_successes", 0)),
            "fallback_rate": float(v.get("fallback_rate", 0.0)),
            "fallback_rate_vs_device_calls": float(v.get("fallback_rate_vs_device_calls", 0.0)),
            "cloud_measured_tokens": int(v.get("cloud_measured_tokens", 0)),
            "cloud_estimated_tokens": int(v.get("cloud_estimated_tokens", 0)),
            "device_measured_tokens": int(v.get("device_measured_tokens", 0)),
            "device_estimated_tokens": int(v.get("device_estimated_tokens", 0)),
            "cache_hits": int(v.get("cache_hits", 0)),
            "cloud_failed_attempts": int(v.get("cloud_failed_attempts", 0)),
            "mock_responses": int(v.get("mock_responses", 0)),
            "fallback_responses": int(v.get("fallback_responses", 0)),
            "heuristic_fallback_outputs": int(v.get("heuristic_fallback_outputs", 0)),
            "provider_failures": int(v.get("provider_failures", 0)),
            "operation_counts": dict(v.get("operation_counts") or {}),
            "operation_fallbacks": dict(v.get("operation_fallbacks") or {}),
            "domain_breakdown": dict(v.get("domain_breakdown") or {}),
        }
        episode_logs.append(rec)
        if v:
            print(
                f"  [REAL-EP {stage} it={iteration}] {rec['scenario']} seed={rec['seed']} "
                f"status={rec['status']} succ={rec['success_rate']:.2f}% "
                f"cloud_calls={rec['cloud_real_calls']} dev_calls={rec['device_real_calls']} "
                f"struct={rec['structured_requests']} fb={rec['fallback_responses']} "
                f"fb_rate={rec['fallback_rate']:.4f} mock={rec['mock_responses']} cache={rec['cache_hits']}"
            )


def _compute_real_status(
    counters: dict[str, Any],
    *,
    real_llm: bool,
    max_fallback_rate: float = 0.0,
) -> str:
    return compute_real_run_status(
        counters,
        real_llm=real_llm,
        max_fallback_rate=max_fallback_rate,
    )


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
    llm_counters: dict[str, Any],
    last_iteration: int,
    attempt: int = 1,
    scheduler_state: dict[str, Any] | None = None,
    failure_info: str | None = None,
) -> Path:
    max_fb_rate = float(getattr(args, "max_fallback_rate", 0.0))
    p_rate, d_rate = compute_fallback_rates(llm_counters)
    llm_counters["fallback_rate"] = p_rate
    llm_counters["fallback_rate_vs_device_calls"] = d_rate
    status = _compute_real_status(
        llm_counters,
        real_llm=bool(args.real_llm),
        max_fallback_rate=max_fb_rate,
    )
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
        "max_fallback_rate": max_fb_rate,
        "decentralized_global_device_attribution": (
            "DecentralizedHybridCoordinator.device_llm returns the first registered domain client "
            "(uav, per fleet insertion order in create_fleet_from_scenario); domain_breakdown tracks all domains."
        ),
    }
    provider_vs_fallback_summary = {
        "cloud_provider_calls": int(llm_counters.get("cloud_real_calls", 0)),
        "device_provider_calls": int(llm_counters.get("device_real_calls", 0)),
        "structured_requests": int(llm_counters.get("structured_requests", 0)),
        "structured_provider_successes": int(llm_counters.get("structured_provider_successes", 0)),
        "structured_retries": int(llm_counters.get("structured_retries", 0)),
        "structured_failures": int(llm_counters.get("structured_failures", 0)),
        "heuristic_fallback_outputs": int(llm_counters.get("fallback_responses", 0)),
        "fallback_rate_vs_structured": p_rate,
        "fallback_rate_vs_device_calls": d_rate,
        "contaminated_episodes": int(llm_counters.get("contaminated_episodes", 0)),
        "clean_episodes": int(llm_counters.get("clean_episodes", 0)),
    }
    manifest = {
        "status": status,
        "contaminated_by_fallbacks": bool(int(llm_counters.get("fallback_responses", 0)) > 0),
        "failure_info": failure_info,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ppo_run_seed": int(args.seed),
        "real_llm": bool(args.real_llm),
        "max_fallback_rate": max_fb_rate,
        "bc_settings": {
            "bc_seeds_per_scenario": int(args.bc_seeds),
            "bc_train_seeds": [int(s) for s in bc_train_seeds],
            "scenarios": list(getattr(args, "scenarios", SCENARIOS)),
            "gamma": hp.gamma,
        },
        "ppo_settings": {
            "training_attempt": int(attempt),
            "iterations": int(args.iterations),
            "iterations_per_run": int(args.iterations_per_run) if getattr(args, "iterations_per_run", None) is not None else None,
            "episodes_per_iter": int(args.episodes_per_iter),
            "eval_interval": int(args.eval_interval),
            "max_steps": int(args.max_steps),
            "workers": int(args.workers),
            "last_completed_iteration": int(last_iteration),
            "scheduler_state": dict(scheduler_state) if scheduler_state is not None else None,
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
            "latest_effective_lr": (log_rows[-1].get("lr") if log_rows else None),
            "latest_entropy_coef": (log_rows[-1].get("entropy_coef") if log_rows else None),
            "latest_param_update_norm": (log_rows[-1].get("param_update_norm") if log_rows else None),
            "latest_weights_changed": (log_rows[-1].get("weights_changed") if log_rows else None),
        },
        "llm_verification_counters": dict(llm_counters),
        "provider_vs_fallback_summary": provider_vs_fallback_summary,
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
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
    try:
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
    except Exception:
        if tmp_manifest.exists():
            tmp_manifest.unlink(missing_ok=True)
        raise
    return manifest_path


def _write_csv(log_csv_path: Path, fieldnames: list[str], log_rows: list[dict[str, Any]]) -> None:
    tmp_csv = log_csv_path.with_name(f".{log_csv_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(log_rows)
        os.replace(tmp_csv, log_csv_path)
    except Exception:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)
        raise


def _atomic_save_npz(npz_path: Path, **arrays: Any) -> None:
    tmp_npz = npz_path.with_name(f".{npz_path.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp_npz, **arrays)
        with np.load(tmp_npz) as check:
            _ = list(check.files)
        os.replace(tmp_npz, npz_path)
    except Exception:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
        raise


def _atomic_save_trainer_state(trainer_state_path: Path, trainer_state: dict[str, Any]) -> None:
    import torch

    required_keys = (
        "iteration",
        "attempt",
        "seed",
        "real_llm",
        "model_state_dict",
        "ref_model_state_dict",
        "optimizer_state_dict",
        "norm_state",
        "ref_norm_state",
        "sample_rng_state",
        "update_rng_state",
        "best_model_state",
        "best_norm_state",
        "log_rows",
        "run_config_signature",
        "scheduler_state",
    )
    tmp_path = trainer_state_path.with_name(f".{trainer_state_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(trainer_state, tmp_path)
        verified = torch.load(tmp_path, map_location="cpu", weights_only=False)
        if not isinstance(verified, dict):
            raise RuntimeError(f"Saved trainer state is not a dict: {tmp_path}")
        missing = [k for k in required_keys if k not in verified]
        if missing:
            raise RuntimeError(f"Saved trainer state missing required keys {missing}: {tmp_path}")
        os.replace(tmp_path, trainer_state_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _build_run_config_signature(
    *,
    args: argparse.Namespace,
    active_scenarios: tuple[str, ...],
    val_seeds: list[int],
    hp: PPOHyperparams,
    th_hash: str,
    real_llm_config: dict[str, Any],
) -> dict[str, Any]:
    sig: dict[str, Any] = {
        "seed": int(args.seed),
        "real_llm": bool(args.real_llm),
        "scenarios": list(active_scenarios),
        "bc_seeds": int(args.bc_seeds),
        "val_seeds_count": int(args.val_seeds_count),
        "val_seeds": [int(s) for s in val_seeds],
        "total_iterations": int(args.iterations),
        "episodes_per_iter": int(args.episodes_per_iter),
        "eval_interval": int(args.eval_interval),
        "max_steps": int(args.max_steps),
        "thresholds_hash": str(th_hash),
        "hyperparameters": {
            "gamma": float(hp.gamma),
            "gae_lambda": float(hp.gae_lambda),
            "clip_eps": float(hp.clip_eps),
            "lr": float(hp.lr),
            "entropy_coef_start": float(hp.entropy_coef_start),
            "entropy_coef_end": float(hp.entropy_coef_end),
            "value_coef": float(hp.value_coef),
            "max_grad_norm": float(hp.max_grad_norm),
            "epochs": int(hp.epochs),
            "minibatch_size": int(hp.minibatch_size),
            "target_kl": float(hp.target_kl),
            "kl_ref_coef": float(hp.kl_ref_coef),
            "hidden_dim": int(hp.hidden_dim),
        },
    }
    if args.real_llm:
        sig["real_llm_config"] = {
            "cloud_provider": real_llm_config.get("cloud_provider"),
            "cloud_model": real_llm_config.get("cloud_model"),
            "cloud_base_url": real_llm_config.get("cloud_base_url"),
            "device_provider": real_llm_config.get("device_provider"),
            "device_model": real_llm_config.get("device_model"),
            "max_fallback_rate": float(real_llm_config.get("max_fallback_rate", 0.0)),
        }
    return sig


def _init_scheduler_state(hp: PPOHyperparams, target_iterations: int) -> dict[str, Any]:
    return {
        "anchor_iter": 0,
        "target_iterations": int(target_iterations),
        "start_lr": float(hp.lr),
        "end_lr": 0.0,
        "lr_anchor_iter": 0,
        "lr_mode": "fresh",
        "start_entropy": float(hp.entropy_coef_start),
        "end_entropy": float(hp.entropy_coef_end),
        "ent_anchor_iter": 0,
        "ent_mode": "fresh",
        "last_lr": float(hp.lr),
        "last_entropy": float(hp.entropy_coef_start),
        "optimizer_reset_count": 0,
    }


def _schedule_fraction(it: int, anchor: int, target: int, mode: str) -> float:
    if mode == "fresh":
        span = max(1, target - anchor)
        return max(0.0, 1.0 - float(it - anchor - 1) / float(span))
    # Continuous monotonic extension without jumping or hitting 0 before target+1
    span = max(1, target - anchor)
    return max(0.0, 1.0 - float(it - anchor) / float(span + 1))


def _compute_schedule_values(sched: dict[str, Any], it: int) -> tuple[float, float]:
    target = int(sched["target_iterations"])
    lr_anchor = int(sched.get("lr_anchor_iter", sched.get("anchor_iter", 0)))
    ent_anchor = int(sched.get("ent_anchor_iter", sched.get("anchor_iter", 0)))
    default_mode = "fresh" if int(sched.get("anchor_iter", 0)) <= 0 else "continue"
    lr_mode = str(sched.get("lr_mode", default_mode))
    ent_mode = str(sched.get("ent_mode", default_mode))

    lr_frac = _schedule_fraction(it, lr_anchor, target, lr_mode)
    ent_frac = _schedule_fraction(it, ent_anchor, target, ent_mode)
    cur_lr = float(sched["end_lr"]) + (float(sched["start_lr"]) - float(sched["end_lr"])) * lr_frac
    cur_ent = float(sched["end_entropy"]) + (float(sched["start_entropy"]) - float(sched["end_entropy"])) * ent_frac
    return cur_lr, cur_ent


def _resolve_scheduler_on_resume(
    state: dict[str, Any],
    optimizer: Any,
    hp: PPOHyperparams,
    *,
    saved_target: int,
    new_target: int,
    last_completed_iter: int,
    reset_optimizer: bool = False,
    resume_lr: float | None = None,
    resume_entropy_start: float | None = None,
) -> tuple[dict[str, Any], bool]:
    sched = state.get("scheduler_state")
    if not isinstance(sched, dict):
        # Recover continuous values for checkpoints created before scheduler_state existed
        rows = state.get("log_rows") or []
        if rows and isinstance(rows[-1], dict) and "lr" in rows[-1]:
            last_lr = float(rows[-1]["lr"])
        else:
            last_lr = float(optimizer.param_groups[0]["lr"])
        old_frac = max(0.0, 1.0 - float(last_completed_iter - 1) / float(max(1, saved_target)))
        last_ent = float(hp.entropy_coef_end + (hp.entropy_coef_start - hp.entropy_coef_end) * old_frac)
        sched = {
            "anchor_iter": 0,
            "target_iterations": int(saved_target),
            "start_lr": float(hp.lr),
            "end_lr": 0.0,
            "lr_anchor_iter": 0,
            "lr_mode": "fresh",
            "start_entropy": float(hp.entropy_coef_start),
            "end_entropy": float(hp.entropy_coef_end),
            "ent_anchor_iter": 0,
            "ent_mode": "fresh",
            "last_lr": last_lr,
            "last_entropy": last_ent,
            "optimizer_reset_count": 0,
        }
    else:
        sched = dict(sched)

    prev_target = int(sched["target_iterations"])
    if int(new_target) < prev_target or int(new_target) < int(last_completed_iter):
        raise ValueError(
            f"Cannot shrink total_iterations from {prev_target} (completed={last_completed_iter}) to {new_target}."
        )

    if reset_optimizer:
        effective_resume_lr = float(resume_lr) if resume_lr is not None else float(hp.lr)
        if effective_resume_lr <= 0.0:
            raise ValueError(f"Resume LR must be > 0 when resetting optimizer, got {effective_resume_lr}")
        target_changed = int(new_target) != prev_target
        if resume_entropy_start is not None:
            if float(resume_entropy_start) < 0.0:
                raise ValueError(f"Resume entropy start must be >= 0, got {resume_entropy_start}")
            start_ent = float(resume_entropy_start)
            ent_anchor = int(last_completed_iter)
            ent_mode = "fresh"
            last_ent = float(resume_entropy_start)
        elif target_changed:
            start_ent = float(sched["last_entropy"])
            ent_anchor = int(last_completed_iter)
            ent_mode = "continue"
            last_ent = float(sched["last_entropy"])
        else:
            start_ent = float(sched.get("start_entropy", hp.entropy_coef_start))
            ent_anchor = int(sched.get("ent_anchor_iter", sched.get("anchor_iter", 0)))
            ent_mode = str(sched.get("ent_mode", "fresh" if int(sched.get("anchor_iter", 0)) <= 0 else "continue"))
            last_ent = float(sched["last_entropy"])

        reset_sched = {
            "anchor_iter": int(last_completed_iter),
            "target_iterations": int(new_target),
            "start_lr": effective_resume_lr,
            "end_lr": 0.0,
            "lr_anchor_iter": int(last_completed_iter),
            "lr_mode": "fresh",
            "start_entropy": start_ent,
            "end_entropy": float(hp.entropy_coef_end),
            "ent_anchor_iter": ent_anchor,
            "ent_mode": ent_mode,
            "last_lr": effective_resume_lr,
            "last_entropy": last_ent,
            "optimizer_reset_count": int(sched.get("optimizer_reset_count", 0)) + 1,
            "last_optimizer_reset_iter": int(last_completed_iter),
        }
        return reset_sched, True

    if int(new_target) == prev_target:
        return sched, False

    # Ordinary monotonic extension (e.g. 2 -> 40): rebase smoothly from the last saved LR and entropy
    # so the first resumed iteration never jumps upward.
    rebased = {
        "anchor_iter": int(last_completed_iter),
        "target_iterations": int(new_target),
        "start_lr": float(sched["last_lr"]),
        "end_lr": 0.0,
        "lr_anchor_iter": int(last_completed_iter),
        "lr_mode": "continue",
        "start_entropy": float(sched["last_entropy"]),
        "end_entropy": float(hp.entropy_coef_end),
        "ent_anchor_iter": int(last_completed_iter),
        "ent_mode": "continue",
        "last_lr": float(sched["last_lr"]),
        "last_entropy": float(sched["last_entropy"]),
        "optimizer_reset_count": int(sched.get("optimizer_reset_count", 0)),
    }
    return rebased, True


def _verify_resume_compatibility(
    saved_state: dict[str, Any],
    current_sig: dict[str, Any],
    *,
    out_dir: Path | None = None,
) -> int:
    """Validate resume config compatibility, allowing monotonic total_iterations extension.

    Returns the previously recorded `total_iterations` target.
    """
    required_state_keys = (
        "iteration",
        "attempt",
        "model_state_dict",
        "ref_model_state_dict",
        "optimizer_state_dict",
        "norm_state",
        "ref_norm_state",
        "sample_rng_state",
        "update_rng_state",
    )
    missing_state_keys = [k for k in required_state_keys if k not in saved_state]
    if missing_state_keys:
        raise RuntimeError(f"Invalid/corrupted checkpoint: missing required keys {missing_state_keys}")

    if int(saved_state.get("seed", current_sig["seed"])) != current_sig["seed"]:
        raise ValueError(
            f"Resume seed mismatch: checkpoint seed={saved_state.get('seed')}, CLI seed={current_sig['seed']}"
        )
    if bool(saved_state.get("real_llm", False)) != current_sig["real_llm"]:
        raise ValueError(
            f"Resume mode mismatch: checkpoint real_llm={saved_state.get('real_llm')}, CLI real_llm={current_sig['real_llm']}"
        )

    last_completed_iter = int(saved_state["iteration"])
    cur_target = int(current_sig["total_iterations"])
    if cur_target < last_completed_iter:
        raise ValueError(
            f"Resume configuration mismatch: total_iterations={cur_target} is below last completed iteration {last_completed_iter}"
        )

    saved_sig = saved_state.get("run_config_signature")
    if saved_sig is not None:
        saved_target = int(saved_sig.get("total_iterations", last_completed_iter))
        mismatches: list[str] = []
        for key, cur_val in current_sig.items():
            if key == "total_iterations":
                if cur_target < saved_target:
                    mismatches.append(
                        f"total_iterations: saved={saved_target!r}, current={cur_target!r} (decreasing target not allowed)"
                    )
                continue
            if key not in saved_sig:
                mismatches.append(f"{key}: saved=<missing>, current={cur_val!r}")
            elif saved_sig[key] != cur_val:
                mismatches.append(f"{key}: saved={saved_sig[key]!r}, current={cur_val!r}")
        if mismatches:
            raise ValueError(
                "Resume configuration mismatch (pass matching parameters or --fresh to start over): "
                + "; ".join(mismatches)
            )
        return saved_target

    # Fallback validation for older checkpoints written before run_config_signature existed
    saved_target = int(saved_state.get("total_iterations", last_completed_iter))
    if out_dir is not None:
        manifest_p = out_dir / "real_run_manifest.json"
        meta_p = out_dir / "acds_policy.meta.json"
        mismatches = []
        if manifest_p.exists():
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            bc_s = man.get("bc_settings", {})
            ppo_s = man.get("ppo_settings", {})
            saved_target = int(ppo_s.get("iterations", saved_target))
            if cur_target < saved_target:
                mismatches.append(f"total_iterations: saved={saved_target}, current={cur_target}")
            if int(bc_s.get("bc_seeds_per_scenario", current_sig["bc_seeds"])) != current_sig["bc_seeds"]:
                mismatches.append(f"bc_seeds: saved={bc_s.get('bc_seeds_per_scenario')}, current={current_sig['bc_seeds']}")
            if list(man.get("seeds", {}).get("val_seeds", current_sig["val_seeds"])) != current_sig["val_seeds"]:
                mismatches.append(f"val_seeds: saved={man.get('seeds', {}).get('val_seeds')}, current={current_sig['val_seeds']}")
            for k in ("episodes_per_iter", "eval_interval", "max_steps"):
                if k in ppo_s and int(ppo_s[k]) != int(current_sig[k]):
                    mismatches.append(f"{k}: saved={ppo_s[k]}, current={current_sig[k]}")
            if man.get("hyperparameters") and man["hyperparameters"] != current_sig["hyperparameters"]:
                mismatches.append(f"hyperparameters: saved={man['hyperparameters']!r}, current={current_sig['hyperparameters']!r}")
        elif meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            saved_target = int(meta.get("total_iterations", saved_target))
            if cur_target < saved_target:
                mismatches.append(f"total_iterations: saved={saved_target}, current={cur_target}")
            if meta.get("thresholds_hash") and meta["thresholds_hash"] != current_sig["thresholds_hash"]:
                mismatches.append(f"thresholds_hash: saved={meta['thresholds_hash']}, current={current_sig['thresholds_hash']}")
            if meta.get("val_seeds") and list(meta["val_seeds"]) != current_sig["val_seeds"]:
                mismatches.append(f"val_seeds: saved={meta['val_seeds']}, current={current_sig['val_seeds']}")
            if meta.get("episodes_per_iter") and int(meta["episodes_per_iter"]) != current_sig["episodes_per_iter"]:
                mismatches.append(f"episodes_per_iter: saved={meta['episodes_per_iter']}, current={current_sig['episodes_per_iter']}")
        if mismatches:
            raise ValueError(
                "Resume configuration mismatch (pass matching parameters or --fresh to start over): "
                + "; ".join(mismatches)
            )
    return saved_target


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PPO-ACDS switching policy.")
    parser.add_argument("--stage", choices=["collect_bc", "bc", "ppo", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=40, help="Total training iteration target.")
    parser.add_argument(
        "--iterations-per-run",
        type=int,
        default=None,
        help="Maximum number of new PPO iterations to run in this invocation.",
    )
    parser.add_argument("--episodes-per-iter", type=int, default=24)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--bc-seeds", type=int, default=35, help="Training seeds per scenario for BC.")
    parser.add_argument(
        "--val-seeds-count",
        type=int,
        default=len(VAL_SEEDS),
        help="Use first N seeds from VAL_SEEDS (5001-5030).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SCENARIOS),
        choices=list(SCENARIOS),
        help="Scenarios to include (defaults to all 3: logistics, inspection, search_rescue).",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--kl-ref-coef", type=float, default=None, help="Override ppo.algo.kl_ref_coef.")
    parser.add_argument("--lr", type=float, default=None, help="Override ppo.algo.lr.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None, help="Path to trainer_state_last.pt.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start fresh even if trainer_state_last.pt already exists in --out.",
    )
    parser.add_argument(
        "--resume-reset-optimizer",
        action="store_true",
        help="Explicitly reset Adam optimizer state and start a fresh LR schedule when resuming.",
    )
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="Explicit positive initial LR to use with --resume-reset-optimizer (defaults to configured LR).",
    )
    parser.add_argument(
        "--resume-entropy-start",
        type=float,
        default=None,
        help="Explicit starting entropy coefficient (>= 0) when recovering with --resume-reset-optimizer.",
    )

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
    parser.add_argument(
        "--max-fallback-rate",
        type=float,
        default=0.0,
        help="Max allowed parse-failure fallback rate (fallbacks / structured_requests); default 0.0 (strict).",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    import torch

    validate_max_fallback_rate(args.max_fallback_rate)

    if args.iterations < 1:
        raise ValueError(f"--iterations must be >= 1, got {args.iterations}")
    if args.iterations_per_run is not None and args.iterations_per_run < 1:
        raise ValueError(f"--iterations-per-run must be >= 1, got {args.iterations_per_run}")
    if args.fresh and args.resume_from is not None:
        raise ValueError("Cannot specify both --fresh and --resume-from.")
    if args.resume_lr is not None:
        if not args.resume_reset_optimizer:
            raise ValueError("--resume-lr requires --resume-reset-optimizer.")
        if float(args.resume_lr) <= 0.0:
            raise ValueError(f"--resume-lr must be > 0.0, got {args.resume_lr}")
    if args.resume_entropy_start is not None:
        if not args.resume_reset_optimizer:
            raise ValueError("--resume-entropy-start requires --resume-reset-optimizer.")
        if float(args.resume_entropy_start) < 0.0:
            raise ValueError(f"--resume-entropy-start must be >= 0.0, got {args.resume_entropy_start}")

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
            "max_fallback_rate": float(args.max_fallback_rate),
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
    attempt = 1
    scheduler_state: dict[str, Any] | None = None

    active_scenarios = tuple(dict.fromkeys(getattr(args, "scenarios", list(SCENARIOS))))
    current_sig = _build_run_config_signature(
        args=args,
        active_scenarios=active_scenarios,
        val_seeds=val_seeds,
        hp=hp,
        th_hash=th_hash,
        real_llm_config=real_llm_config,
    )

    resume_path: Path | None = None
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        resume_path = args.resume_from
    elif not args.fresh and args.stage in ("ppo", "all"):
        if trainer_state_path.exists():
            resume_path = trainer_state_path
        elif any(p.exists() for p in (final_ckpt_path, last_ckpt_path, log_csv_path)):
            raise FileNotFoundError(
                f"Existing training outputs found in {out_dir} without {trainer_state_path}. "
                "Refusing to silently start fresh; restore trainer_state_last.pt or pass --fresh."
            )

    resuming = resume_path is not None
    if args.resume_reset_optimizer and not resuming:
        raise ValueError("--resume-reset-optimizer requires an existing checkpoint to resume from.")
    loaded_state: dict[str, Any] | None = None
    saved_target_iterations = int(args.iterations)
    if resuming:
        assert resume_path is not None
        try:
            loaded_state = torch.load(resume_path, map_location="cpu", weights_only=False)
            if not isinstance(loaded_state, dict):
                raise RuntimeError("Loaded checkpoint payload is not a dict")
        except Exception as exc:
            raise RuntimeError(
                f"Existing checkpoint at {resume_path} is invalid or unreadable ({type(exc).__name__}: {exc}). "
                "Refusing to silently start fresh unless --fresh is explicitly supplied."
            ) from exc
        saved_target_iterations = _verify_resume_compatibility(
            loaded_state, current_sig, out_dir=resume_path.parent
        )
        last_completed_iter = int(loaded_state["iteration"])
        if last_completed_iter >= args.iterations:
            print(
                f"TRAINING COMPLETE: checkpoint at {resume_path} already completed "
                f"{last_completed_iter}/{args.iterations} iterations."
            )
            return 0

    try:
        if not resuming and args.stage in ("collect_bc", "all"):
            print(
                f"[BC-COLLECT] Collecting rule rollouts ({len(train_bc_seeds)} seeds x {len(active_scenarios)} scenarios, "
                f"workers={args.workers}, real_llm={args.real_llm})..."
            )
            dataset = collect_bc_dataset(
                seeds=train_bc_seeds,
                scenarios=active_scenarios,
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
            _atomic_save_npz(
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
                scenarios=active_scenarios,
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
            for sc in active_scenarios:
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
                "entropy_coef",
                "policy_loss",
                "value_loss",
                "clip_fraction",
                "explained_variance",
                "lr",
                "param_update_norm",
                "weights_changed",
                "val_success",
                "val_delta_pp",
            ]

            if resuming:
                assert loaded_state is not None
                state = loaded_state
                model = build_actor_critic(obs_dim=OBS_DIM, hidden_dim=hp.hidden_dim, action_dim=2)
                model.load_state_dict(state["model_state_dict"])
                ref_model = copy.deepcopy(model)
                ref_model.load_state_dict(state["ref_model_state_dict"])
                ref_model.eval()
                for p in ref_model.parameters():
                    p.requires_grad_(False)
                norm = RunningNorm.from_state_dict(state["norm_state"])
                ref_norm = RunningNorm.from_state_dict(state["ref_norm_state"])

                attempt = int(state["attempt"])
                last_completed_iter = int(state["iteration"])
                start_iter = last_completed_iter + 1

                if args.resume_reset_optimizer:
                    resume_init_lr = float(args.resume_lr) if args.resume_lr is not None else float(hp.lr)
                    optimizer = torch.optim.Adam(model.parameters(), lr=resume_init_lr, eps=1e-5)
                else:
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
                if not episode_logs and (out_dir / "real_run_manifest.json").exists():
                    try:
                        prev_man = json.loads((out_dir / "real_run_manifest.json").read_text(encoding="utf-8"))
                        episode_logs = list(prev_man.get("episode_logs", []))
                    except Exception:
                        pass
                llm_counters = copy.deepcopy(state.get("llm_counters", _empty_llm_counters()))
                ppo_train_seeds_used = list(state.get("ppo_train_seeds_used", []))

                scheduler_state, rebased = _resolve_scheduler_on_resume(
                    state,
                    optimizer,
                    hp,
                    saved_target=saved_target_iterations,
                    new_target=int(args.iterations),
                    last_completed_iter=last_completed_iter,
                    reset_optimizer=bool(args.resume_reset_optimizer),
                    resume_lr=args.resume_lr,
                    resume_entropy_start=args.resume_entropy_start,
                )
                next_lr_preview, next_ent_preview = _compute_schedule_values(scheduler_state, start_iter)

                print("[RESUME] Existing checkpoint detected")
                print(f"[RESUME] Previous completed iteration: {last_completed_iter}")
                print(f"[RESUME] New total training target: {args.iterations}")
                print(f"[RESUME] Next iteration: {start_iter}")
                print("[RESUME] Previous BC training will be skipped")
                if args.resume_reset_optimizer:
                    rem_iters = max(1, int(args.iterations) - last_completed_iter)
                    print(
                        f"[RESUME] Optimizer reset: preserved Actor-Critic weights, reset Adam state, "
                        f"fresh LR schedule start_lr={scheduler_state['start_lr']:.7g}, "
                        f"entropy_start={scheduler_state['start_entropy']:.7g} over {rem_iters} remaining iterations"
                    )
                    if float(scheduler_state.get("last_entropy", 0.0)) <= 0.0 and args.resume_entropy_start is None:
                        print(
                            "[RESUME][WARN] Saved scheduler last_entropy=0.0; pass --resume-entropy-start "
                            f"{hp.entropy_coef_start} to re-enable entropy exploration."
                        )
                    print("[RESUME] RNG states and normalizer restored")
                else:
                    print("[RESUME] Optimizer and RNG states restored")
                    if next_lr_preview <= 0.0 or float(scheduler_state.get("last_lr", 0.0)) <= 0.0:
                        raise RuntimeError(
                            f"Refusing ordinary resume with effective LR={next_lr_preview:.6g} <= 0.0 "
                            f"(saved last_lr={scheduler_state.get('last_lr')}). "
                            f"Pass --resume-reset-optimizer --resume-lr {hp.lr} "
                            f"--resume-entropy-start {hp.entropy_coef_start} once to recover optimizer and schedules "
                            "while preserving model weights."
                        )
                print("[RESUME] Previous training logs preserved")
                if rebased:
                    print(
                        f"[RESUME] Schedule updated: anchor={scheduler_state['lr_anchor_iter']}, "
                        f"mode={scheduler_state['lr_mode']}, "
                        f"start_lr={scheduler_state['start_lr']:.7g}, start_entropy={scheduler_state['start_entropy']:.7g}, "
                        f"next_lr={next_lr_preview:.7g}, next_entropy={next_ent_preview:.7g} "
                        f"-> target={args.iterations}"
                    )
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
                scheduler_state = _init_scheduler_state(hp, int(args.iterations))

            pool = create_worker_pool(args.workers)
            try:
                if not resuming:
                    init_val = evaluate_policy_vs_rule(
                        model=model,
                        norm=norm,
                        seeds=val_seeds,
                        scenarios=active_scenarios,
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

                if args.iterations_per_run is not None:
                    end_iter = min(args.iterations, last_completed_iter + int(args.iterations_per_run))
                else:
                    end_iter = args.iterations
                print(f"[PPO] Running iterations {start_iter}..{end_iter} (total target={args.iterations}).")

                for it in range(start_iter, end_iter + 1):
                    cur_lr, cur_ent = _compute_schedule_values(scheduler_state, it)
                    if cur_lr <= 0.0:
                        raise RuntimeError(
                            f"Refusing to run PPO iteration {it} with effective_lr={cur_lr:.6g} <= 0.0. "
                            "Pass --resume-reset-optimizer (with --resume-lr / --resume-entropy-start) once to recover."
                        )
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    scheduler_state["last_lr"] = float(cur_lr)
                    scheduler_state["last_entropy"] = float(cur_ent)

                    ep_seeds = sample_rng.choice(TRAIN_SEEDS, size=args.episodes_per_iter, replace=True)
                    assert_valid_train_val_seeds(ep_seeds, label=f"ppo_iter_{it}")
                    ppo_train_seeds_used.extend([int(s) for s in ep_seeds])
                    model_np = model_to_numpy_state(model)
                    norm_dict = norm.state_dict()

                    tasks = []
                    for k in range(args.episodes_per_iter):
                        sc = active_scenarios[k % len(active_scenarios)]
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

                    effective_lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else float(cur_lr)
                    print(
                        f"[PPO it={it:02d}] pre_update effective_lr={effective_lr:.7g} "
                        f"entropy_coef={cur_ent:.7g}"
                    )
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
                            scenarios=active_scenarios,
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
                            f"lr={stats['effective_lr']:.7g} param_delta={stats['param_update_norm']:.3e} "
                            f"val={val_res['mean_ppo_success']:.2f}% (Δ={val_res['mean_delta_pp']:+.2f} pp, best_it={best_iter})"
                        )
                    else:
                        print(
                            f"[PPO it={it:02d}] ret={np.mean(ep_returns):.3f} succ={mean_succ:.2f}% "
                            f"ovr={ovr_rate:.3f} kl={stats['approx_kl']:.4f} ev={stats['explained_variance']:.3f} "
                            f"lr={stats['effective_lr']:.7g} param_delta={stats['param_update_norm']:.3e}"
                        )

                    if int(batch.ppo_mask.sum()) > 0 and float(stats["effective_lr"]) > 0.0 and float(stats["param_update_norm"]) <= 0.0:
                        print(
                            f"[PPO-DIAG][WARN] it={it} effective_lr={stats['effective_lr']:.7g} > 0 "
                            f"with {int(batch.ppo_mask.sum())} PPO-zone samples produced param_update_norm=0.0"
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
                            "entropy_coef": round(float(cur_ent), 7),
                            "policy_loss": round(stats["policy_loss"], 6),
                            "value_loss": round(stats["value_loss"], 6),
                            "clip_fraction": round(stats["clip_fraction"], 5),
                            "explained_variance": round(stats["explained_variance"], 5),
                            "lr": round(float(stats["effective_lr"]), 7),
                            "param_update_norm": round(float(stats["param_update_norm"]), 8),
                            "weights_changed": int(stats["weights_changed"] > 0.5),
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
                        "total_iterations": int(args.iterations),
                        "attempt": attempt,
                        "seed": int(args.seed),
                        "real_llm": bool(args.real_llm),
                        "thresholds_hash": th_hash,
                        "run_config_signature": current_sig,
                        "scheduler_state": dict(scheduler_state),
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
                    _atomic_save_trainer_state(trainer_state_path, trainer_state)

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
                        attempt=attempt,
                        scheduler_state=scheduler_state,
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
            attempt=attempt,
            scheduler_state=scheduler_state,
        )
        if args.real_llm:
            status = _compute_real_status(
                llm_counters,
                real_llm=True,
                max_fallback_rate=float(args.max_fallback_rate),
            )
            print(f"[REAL-LLM] Manifest written to {manifest_p} (status={status})")
            if status == "INVALID":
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
            attempt=attempt,
            scheduler_state=scheduler_state,
            failure_info=f"{type(exc).__name__}: {exc}",
        )
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
