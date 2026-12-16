"""Behavior cloning warm-start and critic pre-fitting (§1.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.rl.ppo_acds.buffer import compute_mc_returns
from src.rl.ppo_acds.features import OBS_DIM
from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic
from src.rl.ppo_acds.seeds import SCENARIOS, TRAIN_SEEDS, assert_valid_train_val_seeds
from src.rl.ppo_acds.workers import model_to_numpy_state, run_tasks


def aggregate_llm_verifications(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate real-LLM verification counters across episode results."""
    agg: dict[str, Any] = {
        "episodes": len(results),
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
        "operation_counts": {},
        "operation_fallbacks": {},
        "structured_failure_events": [],
        "domain_breakdown": {},
    }
    for r in results:
        v = r.get("llm_verification")
        if not v:
            continue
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
            "reallocate_requests",
            "reallocate_fallbacks",
        ):
            agg[k] += int(v.get(k, 0))
        if int(v.get("fallback_responses", 0)) > 0:
            agg["contaminated_episodes"] += 1
        elif v.get("status") == "VALID":
            agg["clean_episodes"] += 1
        for ev in (v.get("structured_events") or []):
            if ev.get("fallback_count", 0) > 0 or ev.get("retry_count", 0) > 0:
                if len(agg["structured_failure_events"]) < 50:
                    agg["structured_failure_events"].append(dict(ev))

        for op, cnt in (v.get("operation_counts") or {}).items():
            agg["operation_counts"][op] = agg["operation_counts"].get(op, 0) + int(cnt)
        for op, cnt in (v.get("operation_fallbacks") or {}).items():
            agg["operation_fallbacks"][op] = agg["operation_fallbacks"].get(op, 0) + int(cnt)
        for dom, d_stats in (v.get("domain_breakdown") or {}).items():
            dst = agg["domain_breakdown"].setdefault(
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
                dst[dk] += int(d_stats.get(dk, 0))
            for op, cnt in (d_stats.get("operation_counts") or {}).items():
                dst["operation_counts"][op] = dst["operation_counts"].get(op, 0) + int(cnt)
            for op, cnt in (d_stats.get("operation_fallbacks") or {}).items():
                dst["operation_fallbacks"][op] = dst["operation_fallbacks"].get(op, 0) + int(cnt)

    sr = agg["structured_requests"]
    fb = agg["fallback_responses"]
    dc = agg["device_real_calls"]
    agg["fallback_rate"] = (float(fb) / float(sr)) if sr > 0 else (1.0 if fb > 0 else 0.0)
    agg["fallback_rate_vs_device_calls"] = (float(fb) / float(dc)) if dc > 0 else (1.0 if fb > 0 else 0.0)
    return agg


def collect_bc_dataset(
    *,
    seeds: list[int] | None = None,
    scenarios: tuple[str, ...] = SCENARIOS,
    thresholds: dict[str, Any] | None = None,
    workers: int = 1,
    gamma: float = 0.99,
    max_steps: int = 200,
    real_llm: bool = False,
    real_llm_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect rule-only rollouts on training seeds and compute MC returns."""
    if seeds is None:
        # 35 seeds per scenario = 105 episodes (~20k steps)
        seeds = list(TRAIN_SEEDS[:35])
    assert_valid_train_val_seeds(seeds, label="collect_bc_dataset")

    tasks: list[dict[str, Any]] = []
    idx = 0
    for sc in scenarios:
        for s in seeds:
            tasks.append(
                {
                    "task_index": idx,
                    "mode_kind": "rule_collect",
                    "scenario": sc,
                    "seed": int(s),
                    "max_steps": max_steps,
                    "thresholds": thresholds,
                    "real_llm": bool(real_llm),
                    "real_llm_config": dict(real_llm_config or {}),
                }
            )
            idx += 1

    results = run_tasks(tasks, workers=workers)
    llm_summary = aggregate_llm_verifications(results)

    if real_llm:
        from src.rl.real_runner import compute_real_run_status

        max_fb = float((real_llm_config or {}).get("max_fallback_rate", 0.0))
        if len(results) != len(tasks):
            raise RuntimeError(
                f"BC collection incomplete: expected {len(tasks)} episodes, got {len(results)}"
            )
        for res in results:
            v = res.get("llm_verification") or {}
            status = v.get("status", "INVALID")
            if not res.get("trajectory") or status == "INVALID":
                raise RuntimeError(
                    f"Failed or INVALID real-LLM episode cannot enter BC dataset (status={status})"
                )
            if max_fb <= 0.0 and (
                v.get("contaminated_by_fallbacks") or int(v.get("fallback_responses", 0)) > 0 or status != "VALID"
            ):
                raise RuntimeError(
                    f"Contaminated real-LLM episode (status={status}) rejected from clean BC dataset"
                )
        agg_status = compute_real_run_status(llm_summary, real_llm=True, max_fallback_rate=max_fb)
        if agg_status == "INVALID":
            raise RuntimeError(f"Aggregate BC collection marked INVALID: {llm_summary}")

    all_obs, all_rule_act, all_mask, all_mc_ret = [], [], [], []
    ep_summaries = []
    ep_verifications = []
    for res in results:
        traj = res["trajectory"]
        if not traj:
            continue
        rewards = [step["reward"] for step in traj]
        mc_ret = compute_mc_returns(rewards, gamma=gamma)
        all_obs.append(np.stack([step["obs"] for step in traj], axis=0))
        all_rule_act.append(np.array([step["rule_action"] for step in traj], dtype=np.int64))
        all_mask.append(np.array([step["in_ppo_zone"] for step in traj], dtype=bool))
        all_mc_ret.append(mc_ret)
        ep_summaries.append(res["metrics"])
        if res.get("llm_verification"):
            ep_verifications.append(res["llm_verification"])

    return {
        "obs": np.concatenate(all_obs, axis=0).astype(np.float32),
        "rule_actions": np.concatenate(all_rule_act, axis=0).astype(np.int64),
        "ppo_mask": np.concatenate(all_mask, axis=0).astype(bool),
        "mc_returns": np.concatenate(all_mc_ret, axis=0).astype(np.float32),
        "episodes": ep_summaries,
        "llm_verifications": ep_verifications,
        "llm_summary": llm_summary,
    }


def train_bc(
    dataset: dict[str, Any],
    *,
    hidden_dim: int = 64,
    actor_epochs: int = 400,
    critic_epochs: int = 80,
    lr: float = 2e-3,
    batch_size: int = 256,
    target_agreement: float = 0.9995,
    seed: int = 42,
) -> tuple[Any, RunningNorm, dict[str, float]]:
    """Train actor via BC inside the PPO zone and pre-fit critic on MC returns."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    obs = dataset["obs"]
    rule_actions = dataset["rule_actions"]
    ppo_mask = dataset["ppo_mask"]
    mc_returns = dataset["mc_returns"]

    norm = RunningNorm(dim=OBS_DIM)
    norm.update(obs)
    obs_norm = norm.normalize(obs)

    model = build_actor_critic(obs_dim=OBS_DIM, hidden_dim=hidden_dim, action_dim=2)

    # 1. Actor Behavior Cloning on PPO-zone steps
    ppo_obs = obs_norm[ppo_mask]
    ppo_act = rule_actions[ppo_mask]
    n_ppo = len(ppo_obs)

    actor_opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    ce_loss_fn = nn.CrossEntropyLoss()

    ppo_obs_t = torch.from_numpy(ppo_obs)
    ppo_act_t = torch.from_numpy(ppo_act)

    best_agree = 0.0
    best_actor_state = {k: v.clone() for k, v in model.actor.state_dict().items()}
    mb_actor = min(batch_size, max(1, n_ppo))
    final_actor_loss = 0.0

    if n_ppo > 0:
        model.actor.train()
        for _epoch in range(actor_epochs):
            perm = rng.permutation(n_ppo)
            epoch_losses = []
            for start in range(0, n_ppo, mb_actor):
                idx = torch.from_numpy(perm[start : start + mb_actor].astype(np.int64))
                logits = model.actor(ppo_obs_t[idx])
                loss = ce_loss_fn(logits, ppo_act_t[idx])
                actor_opt.zero_grad()
                loss.backward()
                actor_opt.step()
                epoch_losses.append(float(loss.item()))
            final_actor_loss = float(np.mean(epoch_losses))

            model.actor.eval()
            with torch.no_grad():
                preds = model.actor(ppo_obs_t).argmax(dim=-1)
                agree = float((preds == ppo_act_t).float().mean().item())
            if agree > best_agree:
                best_agree = agree
                best_actor_state = {k: v.clone() for k, v in model.actor.state_dict().items()}
            if agree >= target_agreement:
                break
            model.actor.train()

        model.actor.load_state_dict(best_actor_state)

    # 2. Critic Monte-Carlo value pre-fit on all steps
    critic_opt = torch.optim.Adam(model.critic.parameters(), lr=lr)
    all_obs_t = torch.from_numpy(obs_norm)
    all_ret_t = torch.from_numpy(mc_returns)
    n_all = len(obs_norm)
    mb_critic = min(batch_size, max(1, n_all))
    final_critic_loss = 0.0

    model.critic.train()
    for _epoch in range(critic_epochs):
        perm = rng.permutation(n_all)
        c_losses = []
        for start in range(0, n_all, mb_critic):
            idx = torch.from_numpy(perm[start : start + mb_critic].astype(np.int64))
            v_pred = model.critic(all_obs_t[idx]).squeeze(-1)
            loss = 0.5 * ((v_pred - all_ret_t[idx]) ** 2).mean()
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()
            c_losses.append(float(loss.item()))
        final_critic_loss = float(np.mean(c_losses))

    model.eval()
    return model, norm, {
        "bc_ppo_zone_samples": float(n_ppo),
        "bc_total_samples": float(n_all),
        "bc_train_agreement": float(best_agree),
        "bc_actor_loss": final_actor_loss,
        "bc_critic_loss": final_critic_loss,
    }


def evaluate_policy_vs_rule(
    *,
    model: Any,
    norm: RunningNorm,
    seeds: list[int],
    scenarios: tuple[str, ...] = SCENARIOS,
    thresholds: dict[str, Any] | None = None,
    workers: int = 1,
    pool: Any | None = None,
    cached_rule_records: list[dict[str, Any]] | None = None,
    hidden_dim: int = 64,
    max_steps: int = 200,
    checkpoint_id: str = "eval",
    real_llm: bool = False,
    real_llm_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate greedy PPO policy vs A5 rule on paired (scenario, seed) runs."""
    model_np = model_to_numpy_state(model)
    norm_dict = norm.state_dict()
    real_cfg = dict(real_llm_config or {})

    ppo_tasks = []
    rule_tasks = []
    idx = 0
    for sc in scenarios:
        for s in seeds:
            ppo_tasks.append(
                {
                    "task_index": idx,
                    "mode_kind": "ppo_eval",
                    "scenario": sc,
                    "seed": int(s),
                    "max_steps": max_steps,
                    "thresholds": thresholds,
                    "model_state": model_np,
                    "norm_state": norm_dict,
                    "hidden_dim": hidden_dim,
                    "checkpoint_id": checkpoint_id,
                    "real_llm": bool(real_llm),
                    "real_llm_config": real_cfg,
                }
            )
            if cached_rule_records is None:
                rule_tasks.append(
                    {
                        "task_index": idx,
                        "mode_kind": "a5",
                        "scenario": sc,
                        "seed": int(s),
                        "max_steps": max_steps,
                        "thresholds": thresholds,
                        "real_llm": bool(real_llm),
                        "real_llm_config": real_cfg,
                    }
                )
            idx += 1

    ppo_res = run_tasks(ppo_tasks, workers=workers, pool=pool)
    rule_res = (
        cached_rule_records
        if cached_rule_records is not None
        else run_tasks(rule_tasks, workers=workers, pool=pool)
    )

    by_sc: dict[str, dict[str, float]] = {}
    agrees = []
    overrides = 0
    fallbacks = 0
    violations = 0

    for sc in scenarios:
        p_sub = [r["metrics"] for r in ppo_res if r["metrics"]["scenario"] == sc]
        r_sub = [r["metrics"] for r in rule_res if r["metrics"]["scenario"] == sc]
        p_succ = float(np.mean([m["success_rate"] for m in p_sub]))
        r_succ = float(np.mean([m["success_rate"] for m in r_sub]))
        p_sw = float(np.mean([m["switch_count"] for m in p_sub]))
        r_sw = float(np.mean([m["switch_count"] for m in r_sub]))
        p_cc = float(np.mean([m["cloud_planning_calls"] for m in p_sub]))
        r_cc = float(np.mean([m["cloud_planning_calls"] for m in r_sub]))
        by_sc[sc] = {
            "ppo_success": p_succ,
            "rule_success": r_succ,
            "delta_pp": p_succ - r_succ,
            "ppo_switches": p_sw,
            "rule_switches": r_sw,
            "ppo_cloud_calls": p_cc,
            "rule_cloud_calls": r_cc,
        }

    for r in ppo_res:
        d = r["diagnostics"]
        agrees.append(float(d.get("ppo_agreement_with_rule", 1.0)))
        overrides += int(d.get("ppo_override_count", 0))
        fallbacks += int(d.get("ppo_fallback_count", 0))
        violations += int(d.get("hard_guard_violations", 0))

    mean_ppo_succ = float(np.mean([by_sc[sc]["ppo_success"] for sc in scenarios]))
    mean_rule_succ = float(np.mean([by_sc[sc]["rule_success"] for sc in scenarios]))
    mean_ppo_cc = float(np.mean([by_sc[sc]["ppo_cloud_calls"] for sc in scenarios]))
    mean_ppo_sw = float(np.mean([by_sc[sc]["ppo_switches"] for sc in scenarios]))

    return {
        "by_scenario": by_sc,
        "mean_ppo_success": mean_ppo_succ,
        "mean_rule_success": mean_rule_succ,
        "mean_delta_pp": mean_ppo_succ - mean_rule_succ,
        "mean_ppo_cloud_calls": mean_ppo_cc,
        "mean_ppo_switches": mean_ppo_sw,
        "mean_agreement": float(np.mean(agrees)) if agrees else 1.0,
        "total_overrides": overrides,
        "total_fallbacks": fallbacks,
        "total_violations": violations,
        "ppo_records": ppo_res,
        "rule_records": rule_res,
        "llm_summary": aggregate_llm_verifications(
            ppo_res + (rule_res if cached_rule_records is None else [])
        ),
    }
