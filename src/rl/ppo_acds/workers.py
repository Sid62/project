"""Parallel isolated rollout & evaluation workers (spawn-safe, private RNGs)."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any

from src.config import get_thresholds
from src.rl.mock_runner import run_mock_episode
from src.rl.ppo_acds.controller import PPOModeController, RewardWeights
from src.rl.ppo_acds.policy import RunningNorm, build_actor_critic
from src.rl.real_runner import run_real_episode


def _worker_init() -> None:
    pass


def _run_worker_task(task: dict[str, Any]) -> dict[str, Any]:
    mode_kind = task["mode_kind"]  # "a5" | "rule_collect" | "ppo_train" | "ppo_eval"
    scenario = task["scenario"]
    seed = int(task["seed"])
    network_profile = task.get("network_profile", "oscillatory")
    max_steps = int(task.get("max_steps", 200))
    thresholds = task.get("thresholds") or get_thresholds()
    force_margin = float(thresholds.get("ppo", {}).get("acds", {}).get("force_margin", 0.05))
    rw = RewardWeights.from_thresholds(thresholds)

    controller: PPOModeController | None = None
    config_name = "A5"

    if mode_kind == "rule_collect":
        config_name = "A5"
        controller = PPOModeController(
            model=None,
            norm=None,
            checkpoint_id="rule_collect",
            force_margin=force_margin,
            shadow=True,
            reward_weights=rw,
            record_transitions=True,
        )
    elif mode_kind in ("ppo_train", "ppo_eval"):
        import torch
        torch.set_num_threads(1)

        config_name = "A6"
        hidden_dim = int(task.get("hidden_dim", 64))
        model = build_actor_critic(hidden_dim=hidden_dim)
        state_dict = {k: torch.as_tensor(v) for k, v in task["model_state"].items()}
        model.load_state_dict(state_dict)
        model.eval()
        norm = RunningNorm.from_state_dict(task["norm_state"])

        gen = None
        if mode_kind == "ppo_train":
            gen = torch.Generator()

        controller = PPOModeController(
            model=model,
            norm=norm,
            checkpoint_id=str(task.get("checkpoint_id", "in_memory")),
            force_margin=force_margin,
            shadow=False,
            reward_weights=rw,
            stochastic_generator=gen,
            record_transitions=(mode_kind == "ppo_train"),
        )

    real_llm = bool(task.get("real_llm", False))
    real_cfg = dict(task.get("real_llm_config") or {})

    if real_llm:
        if controller is not None:
            if controller.stochastic_generator is not None:
                controller.stochastic_generator.manual_seed(int(task["gen_seed"]))
            controller.reset()
        out = run_real_episode(
            config_name=config_name,
            scenario=scenario,
            seed=seed,
            network_profile=network_profile,
            max_steps=max_steps,
            controller=controller,
            quiet=bool(task.get("quiet", True)),
            thresholds=thresholds,
            **real_cfg,
        )
        out["task_index"] = task.get("task_index", 0)
        return out

    last_exc: Exception | None = None
    for _attempt in range(3):
        try:
            if controller is not None:
                if controller.stochastic_generator is not None:
                    controller.stochastic_generator.manual_seed(int(task["gen_seed"]))
                controller.reset()
            out = run_mock_episode(
                config_name=config_name,
                scenario=scenario,
                seed=seed,
                network_profile=network_profile,
                max_steps=max_steps,
                controller=controller,
                quiet=True,
                thresholds=thresholds,
            )
            out["task_index"] = task.get("task_index", 0)
            return out
        except (FileExistsError, PermissionError) as exc:
            last_exc = exc
    raise last_exc  # type: ignore[misc]


def create_worker_pool(workers: int) -> Any | None:
    if workers <= 1:
        return None
    ctx = mp.get_context("spawn")
    return ctx.Pool(processes=workers, initializer=_worker_init)


def run_tasks(
    tasks: list[dict[str, Any]],
    workers: int = 1,
    pool: Any | None = None,
) -> list[dict[str, Any]]:
    """Run a list of isolated episode tasks sequentially or with spawn Pool."""
    if pool is not None:
        return pool.map(_run_worker_task, tasks)
    if workers <= 1 or len(tasks) <= 1:
        _worker_init()
        return [_run_worker_task(t) for t in tasks]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_worker_init) as local_pool:
        return local_pool.map(_run_worker_task, tasks)


def model_to_numpy_state(model: Any) -> dict[str, Any]:
    """Convert torch state_dict to picklable numpy dict for spawn workers."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
