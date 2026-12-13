#!/usr/bin/env python3
"""Paired A5-vs-A6 evaluation and promotion gate runner (§5 & §8)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_thresholds
from src.rl.ppo_acds.controller import PPOModeController
from src.rl.ppo_acds.gate import run_promotion_gate
from src.rl.ppo_acds.policy import compute_thresholds_hash, load_checkpoint
from src.rl.ppo_acds.seeds import OFFICIAL_EVAL_SEEDS, SCENARIOS
from src.rl.real_runner import (
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_CLOUD_PROVIDER,
    DEFAULT_DEVICE_MODEL,
    DEFAULT_DEVICE_PROVIDER,
    DEFAULT_VLLM_BASE_URL,
    compute_fallback_rates,
    compute_real_run_status,
    run_real_episode,
    validate_max_fallback_rate,
    validate_real_llm_env,
)


def run_real_eval(
    *,
    checkpoint_path: Path,
    out_dir: Path,
    seeds: list[int],
    max_steps: int = 200,
    allow_unpromoted: bool = False,
    cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
    cloud_model: str = DEFAULT_CLOUD_MODEL,
    cloud_base_url: str = DEFAULT_CLOUD_BASE_URL,
    device_provider: str = DEFAULT_DEVICE_PROVIDER,
    device_model: str = DEFAULT_DEVICE_MODEL,
    vllm_base_url: str | None = None,
    max_fallback_rate: float = 0.0,
) -> dict[str, Any]:
    """Run paired A5 vs A6 evaluation with strict real NVIDIA + vLLM inference."""
    threshold = validate_max_fallback_rate(max_fallback_rate)
    validate_real_llm_env(cloud_provider=cloud_provider, device_provider=device_provider)
    vllm_url = vllm_base_url or os.environ.get("VLLM_BASE_URL", DEFAULT_VLLM_BASE_URL)
    th = get_thresholds()

    # Validate checkpoint strictly before running any expensive real-LLM episodes
    _, _, ckpt_meta = load_checkpoint(
        checkpoint_path,
        allow_unpromoted=allow_unpromoted,
        expected_thresholds_hash=compute_thresholds_hash(th),
    )

    rows: list[dict[str, Any]] = []
    totals: dict[str, Any] = {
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
        "contaminated_episodes": 0,
        "clean_episodes": 0,
        "operation_counts": {},
        "operation_fallbacks": {},
        "domain_breakdown": {},
        "ppo_fallbacks": 0,
        "hard_guard_violations": 0,
        "failed_episodes": 0,
    }

    for sc in SCENARIOS:
        for s in seeds:
            recs: dict[str, dict[str, Any]] = {}
            for cfg_name in ("A5", "A6"):
                ctrl = None
                if cfg_name == "A6":
                    ctrl = PPOModeController.from_config(
                        th,
                        shadow=False,
                        checkpoint_path=checkpoint_path,
                        allow_unpromoted=allow_unpromoted,
                    )
                    if ctrl.model is None:
                        raise RuntimeError(
                            f"Refusing real A6 evaluation without loaded policy: {ctrl.fallback_reason}"
                        )
                res = run_real_episode(
                    config_name=cfg_name,
                    scenario=sc,
                    seed=int(s),
                    network_profile="oscillatory",
                    max_steps=max_steps,
                    controller=ctrl,
                    quiet=True,
                    thresholds=th,
                    cloud_provider=cloud_provider,
                    cloud_model=cloud_model,
                    cloud_base_url=cloud_base_url,
                    device_provider=device_provider,
                    device_model=device_model,
                    vllm_base_url=vllm_url,
                    max_fallback_rate=threshold,
                )
                v = res["llm_verification"]
                for k in (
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
                ):
                    totals[k] += int(v.get(k, 0))
                if int(v.get("fallback_responses", 0)) > 0:
                    totals["contaminated_episodes"] += 1
                elif v.get("status") == "VALID":
                    totals["clean_episodes"] += 1
                for op, cnt in (v.get("operation_counts") or {}).items():
                    totals["operation_counts"][op] = totals["operation_counts"].get(op, 0) + int(cnt)
                for op, cnt in (v.get("operation_fallbacks") or {}).items():
                    totals["operation_fallbacks"][op] = totals["operation_fallbacks"].get(op, 0) + int(cnt)
                for dom, d_stats in (v.get("domain_breakdown") or {}).items():
                    d_dst = totals["domain_breakdown"].setdefault(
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
                            "fallback_responses": 0,
                            "mock_responses": 0,
                            "provider_failures": 0,
                            "cache_hits": 0,
                            "measured_total_tokens": 0,
                            "estimated_total_tokens": 0,
                        },
                    )
                    for dk in list(d_dst.keys()):
                        d_dst[dk] += int(d_stats.get(dk, 0))
                if not v.get("is_accepted", False):
                    totals["failed_episodes"] += 1
                recs[cfg_name] = res

            r5, r6 = recs["A5"], recs["A6"]
            m5, m6 = r5["metrics"], r6["metrics"]
            d6 = r6["diagnostics"]
            totals["ppo_fallbacks"] += int(d6.get("ppo_fallback_count", 0))
            totals["hard_guard_violations"] += int(d6.get("hard_guard_violations", 0))

            rows.append(
                {
                    "scenario": sc,
                    "seed": int(s),
                    "a5_success": m5["success_rate"],
                    "a6_success": m6["success_rate"],
                    "delta_pp": m6["success_rate"] - m5["success_rate"],
                    "a5_steps": m5["steps"],
                    "a6_steps": m6["steps"],
                    "a5_switches": m5["switch_count"],
                    "a6_switches": m6["switch_count"],
                    "a5_cloud_calls": m5["cloud_planning_calls"],
                    "a6_cloud_calls": m6["cloud_planning_calls"],
                    "a5_device_calls": m5["device_planning_calls"],
                    "a6_device_calls": m6["device_planning_calls"],
                    "a5_cloud_tokens": m5["cloud_total_tokens"],
                    "a6_cloud_tokens": m6["cloud_total_tokens"],
                    "a5_device_tokens": m5["device_total_tokens"],
                    "a6_device_tokens": m6["device_total_tokens"],
                    "a5_tfr": m5["tfr"],
                    "a6_tfr": m6["tfr"],
                    "a5_cfr": m5["cfr"],
                    "a6_cfr": m6["cfr"],
                    "ppo_agreement": d6.get("ppo_agreement_with_rule", 1.0),
                    "ppo_override_count": d6.get("ppo_override_count", 0),
                    "ppo_zone_decisions": d6.get("ppo_zone_decisions", 0),
                    "ppo_fallback_count": d6.get("ppo_fallback_count", 0),
                    "hard_guard_violations": d6.get("hard_guard_violations", 0),
                    "a5_llm": r5["llm_verification"],
                    "a6_llm": r6["llm_verification"],
                }
            )
            print(
                f"  [REAL-EVAL] {sc:14s} seed={s:2d}: A5={m5['success_rate']:6.2f}% "
                f"vs A6={m6['success_rate']:6.2f}% (Δ={m6['success_rate'] - m5['success_rate']:+.2f} pp)"
            )

    summary_by_scenario: dict[str, Any] = {}
    for sc in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        if not sub:
            continue
        tot_pz = sum(int(r["ppo_zone_decisions"]) for r in sub)
        tot_ovr = sum(int(r["ppo_override_count"]) for r in sub)
        summary_by_scenario[sc] = {
            "n_seeds": len(sub),
            "a5_success_mean": float(np.mean([r["a5_success"] for r in sub])),
            "a6_success_mean": float(np.mean([r["a6_success"] for r in sub])),
            "delta_pp": float(np.mean([r["delta_pp"] for r in sub])),
            "a5_steps_mean": float(np.mean([r["a5_steps"] for r in sub])),
            "a6_steps_mean": float(np.mean([r["a6_steps"] for r in sub])),
            "a5_switches_mean": float(np.mean([r["a5_switches"] for r in sub])),
            "a6_switches_mean": float(np.mean([r["a6_switches"] for r in sub])),
            "a5_cloud_calls_mean": float(np.mean([r["a5_cloud_calls"] for r in sub])),
            "a6_cloud_calls_mean": float(np.mean([r["a6_cloud_calls"] for r in sub])),
            "a5_cloud_tokens_mean": float(np.mean([r["a5_cloud_tokens"] for r in sub])),
            "a6_cloud_tokens_mean": float(np.mean([r["a6_cloud_tokens"] for r in sub])),
            "a5_device_tokens_mean": float(np.mean([r["a5_device_tokens"] for r in sub])),
            "a6_device_tokens_mean": float(np.mean([r["a6_device_tokens"] for r in sub])),
            "a5_tfr_mean": float(np.mean([r["a5_tfr"] for r in sub])),
            "a6_tfr_mean": float(np.mean([r["a6_tfr"] for r in sub])),
            "a5_cfr_mean": float(np.mean([r["a5_cfr"] for r in sub])),
            "a6_cfr_mean": float(np.mean([r["a6_cfr"] for r in sub])),
            "override_rate": (float(tot_ovr) / float(tot_pz)) if tot_pz > 0 else 0.0,
        }

    p_rate, d_rate = compute_fallback_rates(totals)
    totals["fallback_rate"] = p_rate
    totals["fallback_rate_vs_device_calls"] = d_rate
    eval_status = compute_real_run_status(
        totals,
        real_llm=True,
        max_fallback_rate=threshold,
    )
    if (
        not rows
        or totals["ppo_fallbacks"] > 0
        or totals["hard_guard_violations"] > 0
    ):
        eval_status = "INVALID"

    valid_real_eval = bool(eval_status == "VALID")
    accepted_real_eval = bool(eval_status in ("VALID", "REAL_WITH_PARSE_FALLBACKS"))

    payload = {
        "status": eval_status,
        "valid_real_eval": valid_real_eval,
        "accepted_real_eval": accepted_real_eval,
        "max_fallback_rate": threshold,
        "checkpoint": str(checkpoint_path),
        "checkpoint_promoted": bool(ckpt_meta.get("promoted", False)),
        "provider_config": {
            "cloud_provider": cloud_provider,
            "cloud_model": cloud_model,
            "cloud_base_url": cloud_base_url,
            "device_provider": device_provider,
            "device_model": device_model,
            "vllm_base_url": vllm_url,
            "strict_no_cache_no_reuse": True,
            "max_fallback_rate": threshold,
        },
        "llm_verification_totals": totals,
        "summary_by_scenario": summary_by_scenario,
        "rows": rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "ppo_eval_real_results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved real-LLM paired results ({len(rows)} pairs, status={eval_status}, valid={valid_real_eval}) to {out_file}")
    for sc, st in summary_by_scenario.items():
        print(
            f"  {sc:14s}: A5={st['a5_success_mean']:6.2f}% "
            f"vs A6={st['a6_success_mean']:6.2f}% (Δ={st['delta_pp']:+.2f} pp)"
        )

    if eval_status == "INVALID":
        raise RuntimeError(f"Real-LLM evaluation marked INVALID: {totals}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate A5 vs A6 (PPO-ACDS) and run §5 gate.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", default=True, help="Run mock-LLM gate (default).")
    mode_group.add_argument("--real", action="store_true", help="Run with strict real LLM backends.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "ppo" / "acds_policy.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "ppo")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-unpromoted", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional subset of seeds for --real.")
    parser.add_argument("--max-steps", type=int, default=200)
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

    if args.real:
        run_real_eval(
            checkpoint_path=args.checkpoint,
            out_dir=args.out_dir,
            seeds=list(args.seeds) if args.seeds is not None else list(OFFICIAL_EVAL_SEEDS),
            max_steps=args.max_steps,
            allow_unpromoted=args.allow_unpromoted,
            cloud_provider=args.cloud_provider,
            cloud_model=args.cloud_model,
            cloud_base_url=args.cloud_base_url,
            device_provider=args.device_provider,
            device_model=args.device_model,
            vllm_base_url=args.vllm_base_url,
            max_fallback_rate=args.max_fallback_rate,
        )
        return 0

    summary = run_promotion_gate(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    print(f"Promotion Gate Verdict: promoted={summary['promoted']} (attempt={summary['training_attempt']})")
    for k, v in summary["gate_checks"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"Report written to {args.out_dir / 'ppo_eval_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
