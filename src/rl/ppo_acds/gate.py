"""Promotion gate and paired statistical evaluation for PPO-ACDS (§5)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from src.config import get_thresholds
from src.rl.ppo_acds.bc import evaluate_policy_vs_rule
from src.rl.ppo_acds.policy import load_checkpoint, meta_path_for
from src.rl.ppo_acds.seeds import OFFICIAL_EVAL_SEEDS, SCENARIOS, TEST_SEEDS
from src.rl.ppo_acds.workers import create_worker_pool


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni correction across a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap 95% confidence interval for mean difference."""
    if len(diffs) == 0:
        return 0.0, 0.0
    if float(np.std(diffs)) == 0.0:
        m = float(np.mean(diffs))
        return m, m
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _paired_stats_for_scenario(
    a5_records: list[dict[str, Any]],
    a6_records: list[dict[str, Any]],
    *,
    n_boot: int = 5000,
) -> dict[str, Any]:
    a5_by_seed = {int(r["metrics"]["seed"]): r["metrics"] for r in a5_records}
    a6_by_seed = {int(r["metrics"]["seed"]): r["metrics"] for r in a6_records}
    a6_diag_by_seed = {int(r["metrics"]["seed"]): r["diagnostics"] for r in a6_records}
    common_seeds = sorted(set(a5_by_seed) & set(a6_by_seed))

    s5 = np.array([float(a5_by_seed[s]["success_rate"]) for s in common_seeds], dtype=np.float64)
    s6 = np.array([float(a6_by_seed[s]["success_rate"]) for s in common_seeds], dtype=np.float64)
    diffs = s6 - s5

    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=42)

    if len(diffs) < 2 or np.allclose(diffs, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(s6, s5)
        t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
        t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        try:
            w_res = stats.wilcoxon(diffs, zero_method="wilcox")
            w_stat = float(w_res.statistic) if np.isfinite(w_res.statistic) else 0.0
            w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0
        except ValueError:
            w_stat, w_p = 0.0, 1.0

    better = int(np.sum(diffs > 1e-9))
    equal = int(np.sum(np.abs(diffs) <= 1e-9))
    worse = int(np.sum(diffs < -1e-9))

    a5_steps = float(np.mean([a5_by_seed[s]["steps"] for s in common_seeds]))
    a6_steps = float(np.mean([a6_by_seed[s]["steps"] for s in common_seeds]))
    a5_sw = float(np.mean([a5_by_seed[s]["switch_count"] for s in common_seeds]))
    a6_sw = float(np.mean([a6_by_seed[s]["switch_count"] for s in common_seeds]))
    a5_cc = float(np.mean([a5_by_seed[s]["cloud_planning_calls"] for s in common_seeds]))
    a6_cc = float(np.mean([a6_by_seed[s]["cloud_planning_calls"] for s in common_seeds]))

    total_ppo_zone = sum(int(a6_diag_by_seed[s].get("ppo_zone_decisions", 0)) for s in common_seeds)
    total_overrides = sum(int(a6_diag_by_seed[s].get("ppo_override_count", 0)) for s in common_seeds)
    override_rate = (float(total_overrides) / float(total_ppo_zone)) if total_ppo_zone > 0 else 0.0

    return {
        "n_seeds": len(common_seeds),
        "a5_success_mean": float(np.mean(s5)),
        "a6_success_mean": float(np.mean(s6)),
        "delta_pp": float(np.mean(diffs)),
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
        "t_stat": t_stat,
        "t_p_raw": t_p,
        "w_stat": w_stat,
        "w_p_raw": w_p,
        "better": better,
        "equal": equal,
        "worse": worse,
        "a5_steps_mean": a5_steps,
        "a6_steps_mean": a6_steps,
        "a5_switches_mean": a5_sw,
        "a6_switches_mean": a6_sw,
        "a5_cloud_calls_mean": a5_cc,
        "a6_cloud_calls_mean": a6_cc,
        "cloud_call_ratio": (a6_cc / a5_cc) if a5_cc > 0 else 1.0,
        "switch_ratio": (a6_sw / a5_sw) if a5_sw > 0 else 1.0,
        "override_rate": override_rate,
        "total_overrides": total_overrides,
        "total_ppo_zone_decisions": total_ppo_zone,
    }


def _analyze_split(
    eval_res: dict[str, Any],
    *,
    scenarios: tuple[str, ...] = SCENARIOS,
    n_boot: int = 5000,
) -> dict[str, Any]:
    per_sc: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        a5_sub = [r for r in eval_res["rule_records"] if r["metrics"]["scenario"] == sc]
        a6_sub = [r for r in eval_res["ppo_records"] if r["metrics"]["scenario"] == sc]
        per_sc[sc] = _paired_stats_for_scenario(a5_sub, a6_sub, n_boot=n_boot)

    t_adj = holm_bonferroni([per_sc[sc]["t_p_raw"] for sc in scenarios])
    w_adj = holm_bonferroni([per_sc[sc]["w_p_raw"] for sc in scenarios])
    for i, sc in enumerate(scenarios):
        per_sc[sc]["t_p_holm"] = t_adj[i]
        per_sc[sc]["w_p_holm"] = w_adj[i]

    all_a5 = [float(r["metrics"]["success_rate"]) for r in eval_res["rule_records"]]
    all_a6 = [float(r["metrics"]["success_rate"]) for r in eval_res["ppo_records"]]
    pooled_delta = float(np.mean(np.array(all_a6) - np.array(all_a5)))

    return {
        "per_scenario": per_sc,
        "pooled_a5_success": float(np.mean(all_a5)),
        "pooled_a6_success": float(np.mean(all_a6)),
        "pooled_delta_pp": pooled_delta,
        "total_fallbacks": int(eval_res["total_fallbacks"]),
        "total_violations": int(eval_res["total_violations"]),
        "mean_agreement": float(eval_res["mean_agreement"]),
    }


def run_promotion_gate(
    *,
    checkpoint_path: Path | str,
    out_dir: Path | str,
    workers: int = 4,
    thresholds: dict[str, Any] | None = None,
    official_seeds: list[int] | None = None,
    test_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Run full §5 promotion gate, emit reports, and promote checkpoint iff all pass."""
    th = thresholds or get_thresholds()
    gate_cfg = th.get("ppo", {}).get("gate", {})
    margin_pp = float(gate_cfg.get("non_inferiority_margin_pp", 1.0))
    cost_ratio_max = float(gate_cfg.get("cost_ratio_max", 1.15))
    n_boot = int(gate_cfg.get("bootstrap_samples", 5000))

    ckpt = Path(checkpoint_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, norm, meta = load_checkpoint(ckpt, allow_unpromoted=True)
    hidden_dim = int(meta.get("hidden_dim", 64))
    attempt = int(meta.get("training_attempt", 1))

    off_seeds = list(official_seeds) if official_seeds is not None else list(OFFICIAL_EVAL_SEEDS)
    tst_seeds = list(test_seeds) if test_seeds is not None else list(TEST_SEEDS)

    pool = create_worker_pool(workers)
    try:
        # 1. Official evaluation seeds (1..15)
        off_eval = evaluate_policy_vs_rule(
            model=model,
            norm=norm,
            seeds=off_seeds,
            scenarios=SCENARIOS,
            thresholds=th,
            workers=workers,
            pool=pool,
            hidden_dim=hidden_dim,
            checkpoint_id=f"{ckpt.name}:attempt={attempt}",
        )
        off_stats = _analyze_split(off_eval, n_boot=n_boot)

        # 2. Extended held-out test seeds (9001..9100)
        tst_eval = evaluate_policy_vs_rule(
            model=model,
            norm=norm,
            seeds=tst_seeds,
            scenarios=SCENARIOS,
            thresholds=th,
            workers=workers,
            pool=pool,
            hidden_dim=hidden_dim,
            checkpoint_id=f"{ckpt.name}:attempt={attempt}",
        )
        tst_stats = _analyze_split(tst_eval, n_boot=n_boot)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # 3. Determinism check: repeat subset of official seeds (first 2 seeds x 3 scenarios = 6 runs)
    det_seeds = off_seeds[:2]
    det_eval = evaluate_policy_vs_rule(
        model=model,
        norm=norm,
        seeds=det_seeds,
        scenarios=SCENARIOS,
        thresholds=th,
        workers=1,
        hidden_dim=hidden_dim,
        checkpoint_id=f"{ckpt.name}:attempt={attempt}",
    )
    det_map_1 = {
        (r["metrics"]["scenario"], r["metrics"]["seed"]): r["metrics"]
        for r in off_eval["ppo_records"]
        if r["metrics"]["seed"] in det_seeds
    }
    det_map_2 = {
        (r["metrics"]["scenario"], r["metrics"]["seed"]): r["metrics"]
        for r in det_eval["ppo_records"]
    }
    det_fields = ["success_rate", "steps", "switch_count", "cloud_planning_calls", "tokens"]
    determinism_ok = all(
        det_map_1[k][f] == det_map_2[k][f]
        for k in det_map_2
        for f in det_fields
    )

    # Evaluate the 5 gate criteria
    c1_official_no_regression = all(
        off_stats["per_scenario"][sc]["a6_success_mean"] >= off_stats["per_scenario"][sc]["a5_success_mean"] - 1e-9
        for sc in SCENARIOS
    )
    c2_extended_non_inferior = (
        tst_stats["pooled_delta_pp"] >= -1e-9
        and all(
            tst_stats["per_scenario"][sc]["delta_pp"] >= -1e-9
            and tst_stats["per_scenario"][sc]["ci_95_low"] >= -margin_pp - 1e-9
            for sc in SCENARIOS
        )
    )
    c3_no_cost_explosion = all(
        split["per_scenario"][sc]["cloud_call_ratio"] <= cost_ratio_max + 1e-9
        and split["per_scenario"][sc]["switch_ratio"] <= cost_ratio_max + 1e-9
        for split in (off_stats, tst_stats)
        for sc in SCENARIOS
    )
    c4_shield_integrity = (
        off_stats["total_violations"] == 0
        and tst_stats["total_violations"] == 0
        and off_stats["total_fallbacks"] == 0
        and tst_stats["total_fallbacks"] == 0
    )
    c5_determinism = determinism_ok

    promoted = bool(
        c1_official_no_regression
        and c2_extended_non_inferior
        and c3_no_cost_explosion
        and c4_shield_integrity
        and c5_determinism
    )

    # Update checkpoint metadata promotion status
    meta_p = meta_path_for(ckpt)
    meta_updated = dict(meta)
    meta_updated["promoted"] = promoted
    meta_updated["gate_checks"] = {
        "official_no_regression": c1_official_no_regression,
        "extended_non_inferior": c2_extended_non_inferior,
        "no_cost_explosion": c3_no_cost_explosion,
        "shield_integrity": c4_shield_integrity,
        "determinism": c5_determinism,
    }
    meta_p.write_text(json.dumps(meta_updated, indent=2), encoding="utf-8")

    summary = {
        "promoted": promoted,
        "training_attempt": attempt,
        "checkpoint": str(ckpt),
        "gate_checks": meta_updated["gate_checks"],
        "official_1_15": off_stats,
        "extended_9001_9100": tst_stats,
    }

    # Write JSON results (paired records + summary)
    raw_rows = []
    for split_name, ev in (("official", off_eval), ("extended_test", tst_eval)):
        a5_map = {(r["metrics"]["scenario"], r["metrics"]["seed"]): r["metrics"] for r in ev["rule_records"]}
        for r6 in ev["ppo_records"]:
            m6 = r6["metrics"]
            d6 = r6["diagnostics"]
            m5 = a5_map[(m6["scenario"], m6["seed"])]
            raw_rows.append(
                {
                    "split": split_name,
                    "scenario": m6["scenario"],
                    "seed": m6["seed"],
                    "a5_success": m5["success_rate"],
                    "a6_success": m6["success_rate"],
                    "delta_pp": m6["success_rate"] - m5["success_rate"],
                    "a5_steps": m5["steps"],
                    "a6_steps": m6["steps"],
                    "a5_switches": m5["switch_count"],
                    "a6_switches": m6["switch_count"],
                    "a5_cloud_calls": m5["cloud_planning_calls"],
                    "a6_cloud_calls": m6["cloud_planning_calls"],
                    "a5_tokens": m5["tokens"],
                    "a6_tokens": m6["tokens"],
                    "a5_cloud_tokens": m5["cloud_total_tokens"],
                    "a6_cloud_tokens": m6["cloud_total_tokens"],
                    "a5_device_tokens": m5["device_total_tokens"],
                    "a6_device_tokens": m6["device_total_tokens"],
                    "a5_tfr": m5["tfr"],
                    "a6_tfr": m6["tfr"],
                    "a5_cfr": m5["cfr"],
                    "a6_cfr": m6["cfr"],
                    "agreement": d6.get("ppo_agreement_with_rule", 1.0),
                    "override_count": d6.get("ppo_override_count", 0),
                    "ppo_zone_decisions": d6.get("ppo_zone_decisions", 0),
                    "fallback_count": d6.get("ppo_fallback_count", 0),
                    "hard_guard_violations": d6.get("hard_guard_violations", 0),
                }
            )

    (out / "ppo_eval_results.json").write_text(
        json.dumps({"summary": summary, "rows": raw_rows}, indent=2),
        encoding="utf-8",
    )

    if raw_rows:
        with open(out / "ppo_eval_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    md = _format_eval_markdown(summary)
    (out / "ppo_eval_report.md").write_text(md, encoding="utf-8")
    return summary


def _format_eval_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# PPO-ACDS Promotion Gate Evaluation Report (A5 vs A6)",
        "",
        f"- **Checkpoint:** `{summary['checkpoint']}`",
        f"- **Training attempt:** `{summary['training_attempt']}`",
        f"- **Verdict (`promoted`):** `{summary['promoted']}`",
        "",
        "## Gate Checks",
    ]
    for k, v in summary["gate_checks"].items():
        lines.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")

    for label, key in (
        ("Official Evaluation Seeds (1-15)", "official_1_15"),
        ("Extended Held-Out Test Seeds (9001-9100)", "extended_9001_9100"),
    ):
        st = summary[key]
        lines.extend(
            [
                "",
                f"## {label}",
                f"- Pooled mean success: A5 = {st['pooled_a5_success']:.2f}%, A6 = {st['pooled_a6_success']:.2f}%, Δ = {st['pooled_delta_pp']:+.2f} pp",
                f"- Shield violations = {st['total_violations']}, fallbacks = {st['total_fallbacks']}, mean agreement = {st['mean_agreement']:.4f}",
                "",
                "| Scenario | N | A5 (%) | A6 (%) | Δ (pp) | 95% Boot CI | t-p (Holm) | Wilcoxon-p (Holm) | B / E / W | Steps (A5/A6) | Switches (A5/A6) | Cloud Calls (A5/A6) | Override Rate |",
                "|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for sc in SCENARIOS:
            r = st["per_scenario"][sc]
            lines.append(
                f"| {sc} | {r['n_seeds']} | {r['a5_success_mean']:.2f} | {r['a6_success_mean']:.2f} | "
                f"{r['delta_pp']:+.2f} | [{r['ci_95_low']:+.2f}, {r['ci_95_high']:+.2f}] | "
                f"{r['t_p_holm']:.4f} | {r['w_p_holm']:.4f} | "
                f"{r['better']}/{r['equal']}/{r['worse']} | "
                f"{r['a5_steps_mean']:.1f}/{r['a6_steps_mean']:.1f} | "
                f"{r['a5_switches_mean']:.2f}/{r['a6_switches_mean']:.2f} | "
                f"{r['a5_cloud_calls_mean']:.2f}/{r['a6_cloud_calls_mean']:.2f} | "
                f"{r['override_rate']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)
