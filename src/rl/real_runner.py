"""Isolated strict real-LLM episode runner for PPO-ACDS training & evaluation."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import tempfile
from pathlib import Path
from typing import Any

from src.coordination.orchestrator import CONFIGS, DACAConfig, DACAOrchestrator
from src.llm.device_llm_client import aggregate_device_usage
from src.rl.ppo_acds.controller import PPOModeController

DEFAULT_CLOUD_PROVIDER = "nvidia"
DEFAULT_CLOUD_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_CLOUD_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_DEVICE_PROVIDER = "vllm"
DEFAULT_DEVICE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"


def validate_max_fallback_rate(max_fallback_rate: float) -> float:
    val = float(max_fallback_rate)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"--max-fallback-rate must be in [0.0, 1.0], got {max_fallback_rate}")
    return val


def compute_fallback_rates(counters: dict[str, Any]) -> tuple[float, float]:
    """Compute (primary fallback_rate over structured requests, comparison rate over device calls)."""
    fallbacks = int(counters.get("fallback_responses", 0))
    structured = int(counters.get("structured_requests", 0))
    device_calls = int(counters.get("device_real_calls", counters.get("device_api_calls", 0)))

    if structured > 0:
        primary_rate = float(fallbacks) / float(structured)
    else:
        primary_rate = 1.0 if fallbacks > 0 else 0.0

    if device_calls > 0:
        device_rate = float(fallbacks) / float(device_calls)
    else:
        device_rate = 1.0 if fallbacks > 0 else 0.0

    return primary_rate, device_rate


def compute_real_run_status(
    counters: dict[str, Any],
    *,
    real_llm: bool = True,
    max_fallback_rate: float = 0.0,
) -> str:
    """Classify real-LLM execution status consistently across episodes and runs.

    Returns one of:
      - "MOCK": non-real run
      - "VALID": real-LLM run with zero mocks, zero cache hits, zero failures, and zero fallbacks
      - "REAL_WITH_PARSE_FALLBACKS": real-LLM run with nonzero structured parse fallbacks
        within an explicitly configured non-zero `max_fallback_rate`
      - "INVALID": violates real-LLM invariants or exceeds `max_fallback_rate`
    """
    if not real_llm:
        return "MOCK"

    threshold = validate_max_fallback_rate(max_fallback_rate)

    if (
        int(counters.get("mock_responses", 0)) > 0
        or int(counters.get("cache_hits", 0)) > 0
        or int(counters.get("provider_failures", 0)) > 0
        or int(counters.get("failed_episodes", 0)) > 0
        or int(counters.get("cloud_real_calls", 0)) <= 0
        or int(counters.get("device_real_calls", 0)) <= 0
    ):
        return "INVALID"

    fallbacks = int(counters.get("fallback_responses", 0))
    if fallbacks == 0:
        return "VALID"

    primary_rate, _ = compute_fallback_rates(counters)
    if threshold <= 0.0 or primary_rate > threshold + 1e-12:
        return "INVALID"

    return "REAL_WITH_PARSE_FALLBACKS"


def validate_real_llm_env(
    *,
    cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
    device_provider: str = DEFAULT_DEVICE_PROVIDER,
    api_key_env: str = "NVIDIA_API_KEY",
) -> str:
    """Validate required providers and API credentials without falling back to mock."""
    if cloud_provider != "nvidia":
        raise ValueError(f"Real-LLM mode requires cloud provider 'nvidia', got '{cloud_provider}'")
    if device_provider != "vllm":
        raise ValueError(f"Real-LLM mode requires device provider 'vllm', got '{device_provider}'")
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        raise RuntimeError(
            f"Missing required environment variable '{api_key_env}' for real cloud inference."
        )
    return key


def extract_llm_verification(
    orch: DACAOrchestrator,
    metrics_dict: dict[str, Any],
    *,
    cloud_provider: str,
    cloud_model: str,
    device_provider: str,
    device_model: str,
    vllm_base_url: str,
    max_fallback_rate: float = 0.0,
) -> dict[str, Any]:
    """Build strict real-LLM provenance & verification counters from an executed orchestrator."""
    threshold = validate_max_fallback_rate(max_fallback_rate)
    cu = orch.cloud_llm.usage
    du = aggregate_device_usage(orch.device_llms)

    sem_hits = (
        int(getattr(orch.cloud_llm.semantic_cache, "cache_hits", 0))
        if getattr(orch.cloud_llm, "semantic_cache", None) is not None
        else 0
    )
    mock_responses = int(cu.mock_responses) + int(du.mock_responses)
    fallback_responses = int(cu.fallback_responses) + int(du.fallback_responses)
    provider_failures = int(cu.provider_failures) + int(du.provider_failures)
    cache_hits = (
        int(cu.cache_hits)
        + int(cu.cloud_disk_cache_hits)
        + sem_hits
        + int(du.cache_hits)
    )
    cloud_real_calls = int(cu.cloud_api_calls) if cu.mock_responses == 0 else 0
    device_real_calls = int(du.device_api_calls) if du.mock_responses == 0 else 0

    domain_breakdown: dict[str, dict[str, Any]] = {}
    for domain, dc in orch.device_llms.items():
        u = dc.usage
        domain_breakdown[domain] = {
            "device_api_calls": int(u.device_api_calls),
            "structured_requests": int(u.structured_requests),
            "structured_provider_successes": int(u.structured_provider_successes),
            "structured_retries": int(getattr(u, "structured_retries", 0)),
            "structured_failures": int(getattr(u, "structured_failures", 0)),
            "decompose_requests": int(u.decompose_requests),
            "decompose_fallbacks": int(u.decompose_fallbacks),
            "form_coalitions_requests": int(u.form_coalitions_requests),
            "form_coalitions_fallbacks": int(u.form_coalitions_fallbacks),
            "reallocate_requests": int(getattr(u, "reallocate_requests", 0)),
            "reallocate_fallbacks": int(getattr(u, "reallocate_fallbacks", 0)),
            "fallback_responses": int(u.fallback_responses),
            "mock_responses": int(u.mock_responses),
            "provider_failures": int(u.provider_failures),
            "cache_hits": int(u.cache_hits),
            "measured_total_tokens": int(u.measured_total_tokens),
            "estimated_total_tokens": int(u.estimated_total_tokens),
            "operation_counts": {k: int(v) for k, v in u.operation_counts.items()},
            "operation_fallbacks": {k: int(v) for k, v in u.operation_fallbacks.items()},
        }

    base_counters = {
        "cloud_real_calls": cloud_real_calls,
        "device_real_calls": device_real_calls,
        "mock_responses": mock_responses,
        "fallback_responses": fallback_responses,
        "provider_failures": provider_failures,
        "cache_hits": cache_hits,
        "failed_episodes": 0,
        "structured_requests": int(du.structured_requests),
    }
    fallback_rate, fallback_rate_vs_device_calls = compute_fallback_rates(base_counters)
    status = compute_real_run_status(
        base_counters,
        real_llm=True,
        max_fallback_rate=threshold,
    )

    return {
        "status": status,
        "is_valid": bool(status == "VALID"),
        "is_accepted": bool(status in ("VALID", "REAL_WITH_PARSE_FALLBACKS")),
        "contaminated_by_fallbacks": bool(fallback_responses > 0),
        "max_fallback_rate": threshold,
        "cloud_provider": cloud_provider,
        "cloud_model": cloud_model,
        "device_provider": device_provider,
        "device_model": device_model,
        "vllm_base_url": vllm_base_url,
        "cloud_real_calls": cloud_real_calls,
        "device_real_calls": device_real_calls,
        "cloud_network_calls": int(cu.cloud_network_calls),
        "cloud_failed_attempts": int(cu.cloud_failed_attempts),
        "cloud_measured_tokens": int(cu.measured_total_tokens),
        "cloud_estimated_tokens": int(cu.estimated_total_tokens),
        "device_measured_tokens": int(du.measured_total_tokens),
        "device_estimated_tokens": int(du.estimated_total_tokens),
        "mock_responses": mock_responses,
        "fallback_responses": fallback_responses,
        "heuristic_fallback_outputs": fallback_responses,
        "provider_failures": provider_failures,
        "cache_hits": cache_hits,
        "experience_reuse_hits": int(metrics_dict.get("experience_reuse_hits", 0)),
        "structured_requests": int(du.structured_requests),
        "structured_provider_successes": int(du.structured_provider_successes),
        "structured_retries": int(getattr(du, "structured_retries", 0)),
        "structured_failures": int(getattr(du, "structured_failures", 0)),
        "decompose_requests": int(du.decompose_requests),
        "decompose_fallbacks": int(du.decompose_fallbacks),
        "form_coalitions_requests": int(du.form_coalitions_requests),
        "form_coalitions_fallbacks": int(du.form_coalitions_fallbacks),
        "reallocate_requests": int(getattr(du, "reallocate_requests", 0)),
        "reallocate_fallbacks": int(getattr(du, "reallocate_fallbacks", 0)),
        "fallback_rate": fallback_rate,
        "fallback_rate_vs_device_calls": fallback_rate_vs_device_calls,
        "operation_counts": {k: int(v) for k, v in du.operation_counts.items()},
        "operation_fallbacks": {k: int(v) for k, v in du.operation_fallbacks.items()},
        "structured_events": list(getattr(du, "structured_events", [])),
        "domain_breakdown": domain_breakdown,
    }


def run_real_episode(
    *,
    config_name: str = "A5",
    scenario: str = "logistics",
    seed: int = 1,
    network_profile: str = "oscillatory",
    max_steps: int = 200,
    controller: PPOModeController | None = None,
    quiet: bool = True,
    thresholds: dict[str, Any] | None = None,
    cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
    cloud_model: str = DEFAULT_CLOUD_MODEL,
    cloud_base_url: str = DEFAULT_CLOUD_BASE_URL,
    device_provider: str = DEFAULT_DEVICE_PROVIDER,
    device_model: str = DEFAULT_DEVICE_MODEL,
    vllm_base_url: str | None = None,
    max_fallback_rate: float = 0.0,
) -> dict[str, Any]:
    """Run one isolated strict real-LLM episode with all caches/reuse disabled."""
    threshold = validate_max_fallback_rate(max_fallback_rate)
    validate_real_llm_env(cloud_provider=cloud_provider, device_provider=device_provider)
    vllm_url = vllm_base_url or os.environ.get("VLLM_BASE_URL", DEFAULT_VLLM_BASE_URL)

    base_cfg: DACAConfig = CONFIGS[config_name]
    strict_cfg = dataclasses.replace(
        base_cfg,
        use_mock=False,
        cache_responses=False,
        experience_reuse=False,
        semantic_cache=False,
        plan_continuity=False,
        strict_real_llm=True,
        cloud_provider=cloud_provider,
        cloud_model=cloud_model,
        device_provider=device_provider,
        device_model=device_model,
        vllm_base_url=vllm_url,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "scenario": scenario,
            "network_profile": network_profile,
            "seed": seed,
            "config": strict_cfg,
            "max_steps": max_steps,
        }
        if thresholds is not None:
            kwargs["thresholds"] = thresholds
        if controller is not None:
            kwargs["mode_controller"] = controller

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                orch = DACAOrchestrator(**kwargs)
        else:
            orch = DACAOrchestrator(**kwargs)

        # Explicitly enforce strict real-mode settings on all live components
        orch.cloud_llm.config["use_mock"] = False
        orch.cloud_llm.config["cache_responses"] = False
        orch.cloud_llm.config["cache_dir"] = str(cache_dir)
        orch.cloud_llm.config.setdefault("cloud", {})["provider"] = cloud_provider
        orch.cloud_llm.config["cloud"]["model"] = cloud_model
        orch.cloud_llm.config["cloud"]["base_url"] = cloud_base_url
        if getattr(orch.cloud_llm, "semantic_cache", None) is not None:
            orch.cloud_llm.semantic_cache.enabled = False

        if hasattr(orch, "experience_store") and orch.experience_store is not None:
            orch.experience_store.enabled = False
            orch.experience_store.store_path = str(tmp_path / "exp.json")
            orch.experience_store._entries.clear()

        orch.continuity_engine = None
        orch.centralized.continuity_engine = None
        orch.decentralized.continuity_engine = None

        for dc in orch.device_llms.values():
            dc.config["use_mock"] = False
            dc.config["cache_responses"] = False
            dc.config["cache_dir"] = str(cache_dir)
            dc.config["strict_real_llm"] = True
            dc.config["max_fallback_rate"] = threshold
            dc.config.setdefault("device", {})["provider"] = device_provider
            dc.config["device"]["model"] = device_model
            dc.config["device"]["base_url"] = vllm_url

        if controller is not None:
            controller.reset()

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = orch.run()
        else:
            metrics = orch.run()

        raw = metrics.to_dict()
        traj = list(orch.mode_controller.trajectory) if orch.mode_controller is not None else []
        diag = orch.mode_controller.diagnostics() if orch.mode_controller is not None else {}
        verification = extract_llm_verification(
            orch,
            raw,
            cloud_provider=cloud_provider,
            cloud_model=cloud_model,
            device_provider=device_provider,
            device_model=device_model,
            vllm_base_url=vllm_url,
            max_fallback_rate=threshold,
        )

    if verification["status"] == "INVALID":
        raise RuntimeError(
            "Strict real-LLM invariant violated: "
            f"status={verification['status']}, "
            f"mock_responses={verification['mock_responses']}, "
            f"fallback_responses={verification['fallback_responses']}, "
            f"structured_requests={verification['structured_requests']}, "
            f"fallback_rate={verification['fallback_rate']:.4f}, "
            f"max_fallback_rate={threshold:.4f}, "
            f"cache_hits={verification['cache_hits']}, "
            f"provider_failures={verification['provider_failures']}"
        )

    return {
        "metrics": raw,
        "trajectory": traj,
        "diagnostics": diag,
        "llm_verification": verification,
    }
