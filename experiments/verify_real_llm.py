#!/usr/bin/env python3
"""Independent verification of real Cloud LLM (NVIDIA) and Device LLM (vLLM) inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm.cloud_llm_client import CloudLLMClient
from src.llm.device_llm_client import DeviceLLMClient
from src.rl.real_runner import (
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_CLOUD_PROVIDER,
    DEFAULT_DEVICE_MODEL,
    DEFAULT_DEVICE_PROVIDER,
    DEFAULT_VLLM_BASE_URL,
    validate_real_llm_env,
)


def verify_cloud_llm(
    *,
    provider: str = DEFAULT_CLOUD_PROVIDER,
    model: str = DEFAULT_CLOUD_MODEL,
    base_url: str = DEFAULT_CLOUD_BASE_URL,
) -> dict[str, Any]:
    """Send one real prompt to the Cloud LLM and verify zero mock/cache/fallback."""
    validate_real_llm_env(cloud_provider=provider, device_provider=DEFAULT_DEVICE_PROVIDER)
    cfg = {
        "use_mock": False,
        "cache_responses": False,
        "cloud": {
            "provider": provider,
            "api_key_env": "NVIDIA_API_KEY",
            "base_url": base_url,
            "model": model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "enable_thinking": False,
            "override_constrained_max_tokens": True,
            "timeout": 60,
        },
        "device": {
            "provider": DEFAULT_DEVICE_PROVIDER,
            "model": DEFAULT_DEVICE_MODEL,
            "base_url": DEFAULT_VLLM_BASE_URL,
        },
    }
    client = CloudLLMClient(config=cfg, max_retries=2, backoff_base=1.0)
    if getattr(client, "semantic_cache", None) is not None:
        client.semantic_cache.enabled = False
    if getattr(client, "summarizer", None) is not None:
        client.summarizer.enabled = False
    client.opt_prompt_compression = False
    client.opt_constrained_output = False

    resp = client.complete(
        'Respond with valid JSON only: {"status": "ok", "source": "cloud_verify"}',
        system="You are verifying API connectivity. Return JSON only.",
        caller="verify_real_llm",
    )
    if not resp or not str(resp).strip():
        raise RuntimeError("Cloud LLM returned an empty response.")

    u = client.usage
    if u.mock_responses != 0 or u.fallback_responses != 0 or u.cache_hits != 0 or u.provider_failures != 0:
        raise RuntimeError(
            f"Cloud LLM verification failed invariants: mock={u.mock_responses}, "
            f"fallback={u.fallback_responses}, cache={u.cache_hits}, failures={u.provider_failures}"
        )
    if u.successful_calls < 1 or u.cloud_api_calls < 1:
        raise RuntimeError("Cloud LLM did not record a successful real API call.")

    return {
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "response_preview": resp.strip()[:120],
        "diagnostics": dict(getattr(client, "_last_cloud_call_diagnostics", None) or {}),
        "successful_calls": int(u.successful_calls),
        "cloud_api_calls": int(u.cloud_api_calls),
        "measured_tokens": int(u.measured_total_tokens),
        "estimated_tokens": int(u.estimated_total_tokens),
        "mock_responses": int(u.mock_responses),
        "fallback_responses": int(u.fallback_responses),
        "cache_hits": int(u.cache_hits),
        "provider_failures": int(u.provider_failures),
    }


def verify_device_llm(
    *,
    provider: str = DEFAULT_DEVICE_PROVIDER,
    model: str = DEFAULT_DEVICE_MODEL,
    vllm_base_url: str = DEFAULT_VLLM_BASE_URL,
) -> dict[str, Any]:
    """Verify vLLM /models endpoint and send one real Device LLM completion."""
    if provider != "vllm":
        raise ValueError(f"Expected device provider 'vllm', got '{provider}'")

    models_url = f"{vllm_base_url.rstrip('/')}/models"
    r = httpx.get(models_url, timeout=10.0)
    r.raise_for_status()
    served_ids = [m.get("id") for m in r.json().get("data", []) if isinstance(m, dict)]
    if model not in served_ids:
        raise RuntimeError(f"Requested vLLM model '{model}' not found in served models: {served_ids}")

    cfg = {
        "use_mock": False,
        "cache_responses": False,
        "device": {
            "provider": provider,
            "model": model,
            "base_url": vllm_base_url,
            "max_tokens": 64,
            "temperature": 0.0,
        },
    }
    client = DeviceLLMClient(node_id="verify_device", config=cfg)
    resp = client.complete(
        'Respond with valid JSON only: {"status": "ok", "source": "device_verify"}',
        caller="verify_real_llm",
    )
    if not resp or not str(resp).strip():
        raise RuntimeError("Device LLM returned an empty response.")

    u = client.usage
    if u.mock_responses != 0 or u.fallback_responses != 0 or u.cache_hits != 0 or u.provider_failures != 0:
        raise RuntimeError(
            f"Device LLM verification failed invariants: mock={u.mock_responses}, "
            f"fallback={u.fallback_responses}, cache={u.cache_hits}, failures={u.provider_failures}"
        )
    if u.successful_calls < 1 or u.device_api_calls < 1:
        raise RuntimeError("Device LLM did not record a successful real inference call.")

    return {
        "provider": provider,
        "model": model,
        "base_url": vllm_base_url,
        "served_models": served_ids,
        "response_preview": resp.strip()[:120],
        "successful_calls": int(u.successful_calls),
        "device_api_calls": int(u.device_api_calls),
        "measured_tokens": int(u.measured_total_tokens),
        "estimated_tokens": int(u.estimated_total_tokens),
        "mock_responses": int(u.mock_responses),
        "fallback_responses": int(u.fallback_responses),
        "cache_hits": int(u.cache_hits),
        "provider_failures": int(u.provider_failures),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real NVIDIA Cloud LLM and vLLM Device LLM.")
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

    cloud_res = verify_cloud_llm(
        provider=args.cloud_provider,
        model=args.cloud_model,
        base_url=args.cloud_base_url,
    )
    device_res = verify_device_llm(
        provider=args.device_provider,
        model=args.device_model,
        vllm_base_url=args.vllm_base_url,
    )
    report = {"status": "VERIFIED", "cloud": cloud_res, "device": device_res}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

