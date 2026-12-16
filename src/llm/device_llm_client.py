"""Device LLM client for local dispatch and distributed domain-level reasoning."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time

import psutil
import tracemalloc
import numpy as np

import httpx

from src.communication.models import NodeState, PeerMessage, SharedPlan
from src.config import get_llm_config, project_root
from src.llm.exceptions import ExperimentFailed, FailureReport


# PAPER INTERPRETATION NOTE (memory_mb):
# The AutoHMA-LLM base paper's "Memory Usage per Device LLM" is measured here as the
# local orchestrator/controller process's own memory footprint (via
# psutil.Process(os.getpid()).memory_info().rss), NOT the memory required to host or
# run the underlying LLM's own weights/inference engine. This interpretation is based
# on: (1) the paper's reported magnitude (40-70 MB) being 2-3 orders of magnitude too
# small to represent hosting memory for either model the paper uses in this role
# (GPT-4, API-only and not independently inspectable; Llama2-70B, which alone requires
# ~140GB in fp16), and (2) the paper's explicit framing of the Device LLM as a
# lightweight "dispatcher" role, distinct from the "heavy reasoning" attributed to the
# Cloud LLM. This is a documented, evidence-based assumption, not a fact confirmed by
# the paper, since the paper never explicitly states what the metric measures at an
# implementation level.


@dataclass
class DeviceLLMUsage:
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retry_tokens: int = 0
    api_calls: int = 0
    device_api_calls: int = 0
    device_inference_calls: int = 0
    logical_requests: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retried_calls: int = 0
    cache_hits: int = 0
    memory_mb: float = 0.0
    python_heap_delta_mb: float = 0.0
    python_heap_delta_by_device: dict[str, float] = field(default_factory=dict)
    tokens_processed_by_device: dict[str, int] = field(default_factory=dict)
    llm_wait_s: float = 0.0
    device_inference_time_s: float = 0.0
    rss_delta_mb_samples: list[float] = field(default_factory=list)
    heap_delta_mb_samples: list[float] = field(default_factory=list)
    device_llm_memory_mb: dict[str, float] = field(default_factory=dict)
    device_llm_memory_peak_mb: dict[str, float] = field(default_factory=dict)
    device_llm_heap_delta_mb: dict[str, float] = field(default_factory=dict)

    # Measured provider tokens
    measured_prompt_tokens: int = 0
    measured_completion_tokens: int = 0
    measured_total_tokens: int = 0
    measured_api_calls: int = 0

    # Estimated tokens
    estimated_prompt_tokens: int = 0
    estimated_completion_tokens: int = 0
    estimated_total_tokens: int = 0
    estimated_api_calls: int = 0

    # Real-LLM provenance / strict verification counters
    mock_responses: int = 0
    fallback_responses: int = 0
    provider_failures: int = 0
    structured_requests: int = 0
    structured_provider_successes: int = 0
    structured_retries: int = 0
    structured_failures: int = 0
    decompose_requests: int = 0
    decompose_fallbacks: int = 0
    form_coalitions_requests: int = 0
    form_coalitions_fallbacks: int = 0
    reallocate_requests: int = 0
    reallocate_fallbacks: int = 0
    operation_counts: dict[str, int] = field(default_factory=dict)
    operation_fallbacks: dict[str, int] = field(default_factory=dict)
    structured_events: list[dict[str, Any]] = field(default_factory=list)

    def record_measured_tokens(self, prompt_tokens: int, completion_tokens: int, total_tokens: int | None = None) -> None:
        tot = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        self.measured_prompt_tokens += prompt_tokens
        self.measured_completion_tokens += completion_tokens
        self.measured_total_tokens += tot
        self.measured_api_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += tot
        self.tokens = self.total_tokens

    def record_estimated_tokens(self, prompt_tokens: int, completion_tokens: int, total_tokens: int | None = None) -> None:
        tot = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        self.estimated_prompt_tokens += prompt_tokens
        self.estimated_completion_tokens += completion_tokens
        self.estimated_total_tokens += tot
        self.estimated_api_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += tot
        self.tokens = self.total_tokens

    def reset(self) -> None:
        self.tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.retry_tokens = 0
        self.api_calls = 0
        self.device_api_calls = 0
        self.device_inference_calls = 0
        self.logical_requests = 0
        self.successful_calls = 0
        self.failed_calls = 0
        self.retried_calls = 0
        self.cache_hits = 0
        self.memory_mb = 0.0
        self.python_heap_delta_mb = 0.0
        self.python_heap_delta_by_device = {}
        self.tokens_processed_by_device = {}
        self.llm_wait_s = 0.0
        self.device_inference_time_s = 0.0
        self.rss_delta_mb_samples = []
        self.heap_delta_mb_samples = []
        self.device_llm_memory_mb = {}
        self.device_llm_memory_peak_mb = {}
        self.device_llm_heap_delta_mb = {}
        self.measured_prompt_tokens = 0
        self.measured_completion_tokens = 0
        self.measured_total_tokens = 0
        self.measured_api_calls = 0
        self.estimated_prompt_tokens = 0
        self.estimated_completion_tokens = 0
        self.estimated_total_tokens = 0
        self.estimated_api_calls = 0
        self.mock_responses = 0
        self.fallback_responses = 0
        self.provider_failures = 0
        self.structured_requests = 0
        self.structured_provider_successes = 0
        self.structured_retries = 0
        self.structured_failures = 0
        self.decompose_requests = 0
        self.decompose_fallbacks = 0
        self.form_coalitions_requests = 0
        self.form_coalitions_fallbacks = 0
        self.reallocate_requests = 0
        self.reallocate_fallbacks = 0
        self.operation_counts = {}
        self.operation_fallbacks = {}
        self.structured_events = []


@dataclass
class DeviceLLMClient:
    """
    One Device LLM per agent-type domain (e.g. uav, vehicle, robot).

    Manages all robots of that type via ``managed_agent_ids``. Performs LLM
    reasoning only — no networking. Legacy per-agent instances (node_id = agent
    id) remain supported until orchestrator migration completes.
    """

    config: dict[str, Any] = field(default_factory=get_llm_config)
    usage: DeviceLLMUsage = field(default_factory=DeviceLLMUsage)
    node_id: str = "device_0"
    managed_agent_ids: list[str] = field(default_factory=list)
    node_state: NodeState | None = None
    run_config: Any | None = None
    max_structured_retries: int = 2
    _active_vllm_options: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _vllm_json_mode_supported: bool = field(default=True, init=False, repr=False)
    _last_vllm_finish_reason: str | None = field(default=None, init=False, repr=False)
    _last_http_error_details: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _cached_served_model_id: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.node_state is None:
            managed = list(self.managed_agent_ids) or [self.node_id]
            self.node_state = NodeState(node_id=self.node_id, managed_agent_ids=managed)
        else:
            if self.node_state.node_id != self.node_id:
                self.node_state.node_id = self.node_id
            if self.managed_agent_ids:
                self.node_state.managed_agent_ids = list(self.managed_agent_ids)
            elif self.node_state.managed_agent_ids:
                self.managed_agent_ids = list(self.node_state.managed_agent_ids)
            else:
                self.managed_agent_ids = [self.node_id]
                self.node_state.managed_agent_ids = [self.node_id]

    @property
    def domain_id(self) -> str:
        return self.node_id

    @classmethod
    def for_domain(
        cls,
        domain_id: str,
        managed_agent_ids: list[str],
        config: dict[str, Any] | None = None,
    ) -> DeviceLLMClient:
        """Factory for a domain-scoped Device LLM instance."""
        cfg = config if config is not None else get_llm_config()
        return cls(
            config=cfg,
            node_id=domain_id,
            managed_agent_ids=list(managed_agent_ids),
        )

    def _cache_path(self, prompt: str) -> Path | None:
        if not self.config.get("cache_responses", True):
            return None
        cache_dir = project_root() / self.config.get("cache_dir", ".llm_cache")
        cache_dir.mkdir(exist_ok=True)
        key = hashlib.sha256(f"{self.node_id}:{prompt}".encode()).hexdigest()[:16]
        return cache_dir / f"device_{key}.json"

    current_step: int = 0

    def set_step(self, step: int) -> None:
        self.current_step = step

    def complete(
        self,
        prompt: str,
        caller: str = "device_complete",
        coalition_id: int = 0,
        *,
        json_mode: bool = False,
        system_prompt: str = "",
        max_tokens_override: int | None = None,
    ) -> str:
        self.usage.logical_requests += 1
        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss
        snapshot_before = tracemalloc.take_snapshot() if tracemalloc.is_tracing() else None

        t_start = time.perf_counter()
        step = getattr(self, "current_step", 0)
        cache_path = self._cache_path(prompt)
        cache_hit = False
        if cache_path and cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                data = json.load(f)
                before = self.usage.device_api_calls
                # Cache hit: DO NOT add inference tokens or increment actual device API calls!
                self.usage.cache_hits += 1
                self.usage.successful_calls += 1
                after = self.usage.device_api_calls
                cache_hit = True
                elapsed = time.perf_counter() - t_start
                self.usage.llm_wait_s += elapsed
                self.usage.device_inference_time_s += elapsed
                print(f"[COUNTER] metric=device_planning_calls step={step} before={before} after={after} reason={caller} caller=DeviceLLMClient.complete()")
                print(f"[DEVICE_COMPLETE] timestamp={time.time():.4f} step={step} caller={caller} domain={self.node_id} coalition_id={coalition_id} cache=HIT latency={elapsed:.4f}s")
                return data["response"]

        if self.config.get("use_mock", True):
            before = self.usage.device_api_calls
            response = self._mock_response(prompt)
            self.usage.mock_responses += 1
            p_tok = len(prompt.split())
            c_tok = len(response.split())
            t_tok = p_tok + c_tok
            self.usage.record_estimated_tokens(p_tok, c_tok, t_tok)
            self.usage.device_inference_calls += 1
            self.usage.device_api_calls += 1
            self.usage.api_calls = self.usage.device_api_calls
            self.usage.successful_calls += 1
            self.usage.operation_counts[caller] = self.usage.operation_counts.get(caller, 0) + 1

            elapsed = time.perf_counter() - t_start
            self.usage.llm_wait_s += elapsed
            self.usage.device_inference_time_s += elapsed
            after = before + 1

            rss_after = proc.memory_info().rss
            snapshot_after = tracemalloc.take_snapshot() if tracemalloc.is_tracing() else None

            rss_delta = max(0.0, (rss_after - rss_before) / (1024 * 1024))
            self.usage.rss_delta_mb_samples.append(rss_delta)

            if snapshot_before and snapshot_after:
                stats = snapshot_after.compare_to(snapshot_before, "lineno")
                heap_delta_bytes = sum(stat.size_diff for stat in stats if stat.size_diff > 0)
                heap_delta_mb = heap_delta_bytes / (1024 * 1024)
            else:
                heap_delta_mb = 0.0
            self.usage.heap_delta_mb_samples.append(heap_delta_mb)

            # Whole-process RSS at time of domain call (system-level, kept for backward compatibility)
            self.usage.memory_mb = rss_after / (1024 * 1024)
            self.usage.python_heap_delta_mb = max(self.usage.python_heap_delta_mb, heap_delta_mb)

            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"response": response, "tokens": t_tok, "prompt_tokens": p_tok, "completion_tokens": c_tok, "is_measured": False}, f)
            return response
        else:
            before = self.usage.device_api_calls
            provider = self.config.get("device", {}).get("provider", "ollama")
            model = self.config.get("device", {}).get("model", "unknown")
            start = time.perf_counter()
            is_measured = True
            self._last_vllm_finish_reason = None
            self._last_http_error_details = None
            prev_opts = getattr(self, "_active_vllm_options", {})
            self._active_vllm_options = {
                "operation": caller,
                "json_mode": bool(json_mode),
                "system_prompt": system_prompt,
                "max_tokens": max_tokens_override,
            }
            try:
                if provider == "vllm":
                    call_res = self._vllm_call(prompt)
                else:
                    call_res = self._ollama_call(prompt)
                if len(call_res) == 5:
                    response, p_tok, c_tok, t_tok, is_measured = call_res
                else:
                    response, p_tok, c_tok, t_tok = call_res
                if not response or not str(response).strip():
                    raise RuntimeError(f"Empty response from device provider '{provider}'")
            except Exception as e:
                self.usage.failed_calls += 1
                self.usage.provider_failures += 1
                http_details = getattr(self, "_last_http_error_details", None)
                http_status = http_details.get("http_status") if isinstance(http_details, dict) else None
                resp_preview = (
                    str(http_details.get("response_body", ""))
                    if isinstance(http_details, dict) and http_details.get("response_body")
                    else None
                )
                reason_suffix = f":HTTP_{http_status}" if http_status is not None else ""
                report = FailureReport(
                    experiment_status="FAILED",
                    failure_reason=f"DeviceLLM_{provider}_Error:{type(e).__name__}{reason_suffix}",
                    provider=provider,
                    model=model,
                    simulation_step=step,
                    retry_count=1,
                    exception_type=type(e).__name__,
                    domain=self.node_id,
                    operation=caller,
                    response_preview=resp_preview,
                    http_status=http_status,
                    http_error_details=dict(http_details) if isinstance(http_details, dict) else None,
                )
                report.log()
                report.persist()
                raise ExperimentFailed(report) from e
            finally:
                self._active_vllm_options = prev_opts
            elapsed = time.perf_counter() - start
            if is_measured:
                self.usage.record_measured_tokens(p_tok, c_tok, t_tok)
            else:
                self.usage.record_estimated_tokens(p_tok, c_tok, t_tok)
            self.usage.device_inference_calls += 1
            self.usage.device_api_calls += 1
            self.usage.api_calls = self.usage.device_api_calls
            self.usage.successful_calls += 1
            self.usage.operation_counts[caller] = self.usage.operation_counts.get(caller, 0) + 1

            self.usage.llm_wait_s += elapsed
            self.usage.device_inference_time_s += elapsed
            after = before + 1

            rss_after = proc.memory_info().rss
            snapshot_after = tracemalloc.take_snapshot() if tracemalloc.is_tracing() else None

            rss_delta = max(0.0, (rss_after - rss_before) / (1024 * 1024))
            self.usage.rss_delta_mb_samples.append(rss_delta)

            if snapshot_before and snapshot_after:
                stats = snapshot_after.compare_to(snapshot_before, "lineno")
                heap_delta_bytes = sum(stat.size_diff for stat in stats if stat.size_diff > 0)
                heap_delta_mb = heap_delta_bytes / (1024 * 1024)
            else:
                heap_delta_mb = 0.0
            self.usage.heap_delta_mb_samples.append(heap_delta_mb)

            # Whole-process RSS at time of domain call (system-level, kept for backward compatibility)
            self.usage.memory_mb = rss_after / (1024 * 1024)
            self.usage.python_heap_delta_mb = max(self.usage.python_heap_delta_mb, heap_delta_mb)

            print(f"[COUNTER] metric=device_planning_calls step={step} before={before} after={after} reason={caller} caller=DeviceLLMClient.complete()")
            print(f"[DEVICE_COMPLETE] timestamp={time.time():.4f} step={step} caller={caller} domain={self.node_id} coalition_id={coalition_id} cache=MISS latency={elapsed:.4f}s")
            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"response": response, "tokens": t_tok, "prompt_tokens": p_tok, "completion_tokens": c_tok, "is_measured": is_measured}, f)
            return response

    def _ollama_call(self, prompt: str) -> tuple[str, int, int, int, bool]:
        device = self.config["device"]
        base_url = device.get("base_url", "http://localhost:11434")
        model = device.get("model", "llama3.1:8b")
        timeout_s = 420.0

        prompt_chars = len(prompt)
        approx_tokens = prompt_chars // 4
        print(f"[OLLAMA-REQUEST] domain={self.node_id} model={model} "
              f"url={base_url}/api/generate timeout={timeout_s}s "
              f"prompt_chars={prompt_chars} approx_tokens={approx_tokens}")

        t_start = time.perf_counter()
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": device.get("temperature", 0.1),
                        "num_gpu": device.get("num_gpu", -1),
                        "num_predict": device.get("max_tokens", 200),
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response", "")
            has_eval = bool("prompt_eval_count" in data or "eval_count" in data)
            p_tok = data.get("prompt_eval_count", len(prompt.split()))
            c_tok = data.get("eval_count", len(text.split()))
            t_tok = p_tok + c_tok
        t_elapsed = time.perf_counter() - t_start

        print(f"[OLLAMA-RESPONSE] domain={self.node_id} elapsed={t_elapsed:.2f}s "
              f"response_chars={len(text)} response_tokens={c_tok} "
              f"prompt_eval_count={p_tok} "
              f"eval_duration_ns={data.get('eval_duration')} "
              f"prompt_eval_duration_ns={data.get('prompt_eval_duration')} "
              f"load_duration_ns={data.get('load_duration')}")
        return text, p_tok, c_tok, t_tok, has_eval

    def _vllm_call(self, prompt: str) -> tuple[str, int, int, int, bool]:
        """OpenAI-compatible vLLM server endpoint."""
        device = self.config["device"]
        base_url = device.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/")
        model = device.get("model", "meta-llama/Llama-3.1-8B-Instruct")
        opts = getattr(self, "_active_vllm_options", {}) or {}
        max_tokens = int(opts.get("max_tokens") or device.get("max_tokens", 512))
        json_mode = bool(opts.get("json_mode", False))
        sys_prompt = str(opts.get("system_prompt") or "")

        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        elif json_mode:
            messages.append(
                {
                    "role": "system",
                    "content": "You return strictly valid JSON objects matching the requested schema.",
                }
            )
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": device.get("temperature", 0.0),
        }
        use_response_format = json_mode and bool(getattr(self, "_vllm_json_mode_supported", True))
        if use_response_format:
            payload["response_format"] = {"type": "json_object"}

        endpoint = f"{base_url}/chat/completions"
        operation = str(opts.get("operation") or "device_complete")
        domain = self.node_id
        simulation_step = int(getattr(self, "current_step", 0))
        prompt_chars = len(prompt)
        total_msg_chars = sum(len(str(m.get("content", ""))) for m in messages)
        estimated_prompt_tokens = max(1, total_msg_chars // 4)

        def _capture_http_error(http_client: Any, resp_obj: Any) -> dict[str, Any]:
            raw_text = getattr(resp_obj, "text", None)
            if not isinstance(raw_text, str):
                content_bytes = getattr(resp_obj, "content", None)
                if isinstance(content_bytes, (bytes, bytearray)):
                    raw_text = content_bytes.decode("utf-8", errors="replace")
                else:
                    raw_text = ""
            if not raw_text:
                try:
                    err_json = resp_obj.json()
                    if isinstance(err_json, dict) and err_json:
                        raw_text = json.dumps(err_json)
                except Exception:
                    pass
            body_preview = self._sanitize_preview(raw_text, max_len=1000)

            served_model = getattr(self, "_cached_served_model_id", None)
            if not served_model:
                served_model = model
                try:
                    if hasattr(http_client, "get"):
                        models_resp = http_client.get(f"{base_url}/models")
                        if getattr(models_resp, "status_code", None) == 200:
                            m_data = models_resp.json()
                            if isinstance(m_data, dict):
                                entries = m_data.get("data", [])
                                if isinstance(entries, list) and entries and isinstance(entries[0], dict):
                                    mid = entries[0].get("id")
                                    if isinstance(mid, str) and mid.strip():
                                        served_model = mid.strip()
                                        self._cached_served_model_id = served_model
                except Exception:
                    pass

            details = {
                "http_status": int(resp_obj.status_code),
                "response_body": body_preview,
                "served_model_id": str(served_model),
                "configured_model_id": str(model),
                "endpoint": endpoint,
                "prompt_chars": int(prompt_chars),
                "total_message_chars": int(total_msg_chars),
                "estimated_prompt_tokens": int(estimated_prompt_tokens),
                "requested_max_tokens": int(max_tokens),
                "operation": operation,
                "domain": domain,
                "simulation_step": simulation_step,
            }
            self._last_http_error_details = details
            print(
                f"[VLLM-HTTP-ERROR] status={details['http_status']} domain={domain} "
                f"operation={operation} step={simulation_step} endpoint={endpoint} "
                f"served_model={served_model} prompt_chars={prompt_chars} "
                f"est_prompt_tokens={estimated_prompt_tokens} max_tokens={max_tokens} "
                f"body={body_preview!r}"
            )
            return details

        with httpx.Client(timeout=520.0) as client:
            resp = client.post(endpoint, json=payload)
            if use_response_format and resp.status_code in (400, 422):
                err_txt = getattr(resp, "text", "")
                err_low = err_txt.lower() if isinstance(err_txt, str) else ""
                is_context_overflow = any(
                    tok in err_low
                    for tok in ("maximum context length", "max_model_len", "context length is", "too many tokens")
                )
                if not is_context_overflow:
                    # Older or non-supporting OpenAI-compatible deployments reject response_format;
                    # disable it for this client instance and retry once without it.
                    self._vllm_json_mode_supported = False
                    payload.pop("response_format", None)
                    resp = client.post(endpoint, json=payload)
            if int(getattr(resp, "status_code", 200)) >= 400:
                details = _capture_http_error(client, resp)
                try:
                    resp.raise_for_status()
                except Exception as exc:
                    raise httpx.HTTPStatusError(
                        (
                            f"vLLM HTTP {details['http_status']} at {endpoint} "
                            f"(domain={domain}, op={operation}, step={simulation_step}, "
                            f"served_model={details['served_model_id']}, "
                            f"prompt_chars={prompt_chars}, est_prompt_tokens={estimated_prompt_tokens}, "
                            f"max_tokens={max_tokens}): {details['response_body']}"
                        ),
                        request=getattr(exc, "request", None),
                        response=resp,
                    ) from exc
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            self._last_vllm_finish_reason = choice.get("finish_reason")
            text = choice["message"]["content"]
            usage = data.get("usage", {})
            has_usage = bool(usage and "prompt_tokens" in usage)
            p_tok = usage.get("prompt_tokens", len(prompt.split()))
            c_tok = usage.get("completion_tokens", len(text.split()))
            t_tok = usage.get("total_tokens", p_tok + c_tok)
            return text, p_tok, c_tok, t_tok, has_usage

    def _agent_id(self, agent: dict) -> str:
        return str(agent.get("id", agent.get("agent_id", "")))

    def _mock_assignments_from_inputs(
        self, agents: list[dict], subtasks: list[dict]
    ) -> dict[str, list[str]]:
        assignments: dict[str, list[str]] = {}
        if not agents:
            return assignments
        for i, st in enumerate(subtasks):
            st_id = str(st.get("id", st.get("subtask_id", f"T_{i}")))
            assignments[st_id] = [self._agent_id(agents[i % len(agents)])]
        return assignments

    def _mock_coalitions_from_inputs(self, agents: list[dict]) -> list[dict]:
        coalitions: list[dict] = []
        for i in range(0, len(agents), 2):
            group = [self._agent_id(a) for a in agents[i : i + 2] if self._agent_id(a)]
            if group:
                coalitions.append({"coalition_id": len(coalitions), "members": group})
        return coalitions

    def _extract_labeled_json(self, prompt: str, label: str) -> Any | None:
        low_prompt = prompt.lower()
        low_label = label.lower() + ":"
        idx = low_prompt.find(low_label)
        if idx < 0:
            return None
        rest = prompt[idx + len(low_label) :].lstrip()
        if not rest:
            return None
        opener = rest[0]
        if opener not in "[{":
            return None
        closer = "]" if opener == "[" else "}"
        depth = 0
        in_string = False
        escape = False
        for pos, ch in enumerate(rest):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(rest[: pos + 1])
                    except json.JSONDecodeError:
                        return None
        return None

    def _mock_response(self, prompt: str) -> str:
        pl = prompt.lower()
        managed = self.managed_agent_ids or [self.node_id]
        if "decompose" in pl or "task decomposer" in pl:
            agents = self._extract_labeled_json(prompt, "Agents")
            subtasks = self._extract_labeled_json(prompt, "Subtasks")
            if isinstance(agents, list) and isinstance(subtasks, list):
                return json.dumps({"assignments": self._mock_assignments_from_inputs(agents, subtasks)})
        if "coalition" in pl:
            agents = self._extract_labeled_json(prompt, "Agents")
            if isinstance(agents, list):
                return json.dumps({"coalitions": self._mock_coalitions_from_inputs(agents)})
        if "dispatch" in pl:
            return json.dumps({"dispatched": True, "assignments": {}})
        if "plan_local" in pl or "plan locally" in pl:
            assignments = {aid: f"T_{i}" for i, aid in enumerate(managed)}
            return json.dumps({
                "action": "plan_local",
                "domain": self.node_id,
                "assignments": assignments,
                "plan_version": 1,
            })
        if "review" in pl and "peer" in pl:
            return json.dumps({"approved": True, "revision": {}, "comments": "ok"})
        if "merge" in pl and "peer" in pl:
            return json.dumps({
                "merged_plan": {"assignments": {}, "subtasks": []},
                "version": 2,
            })
        if "respond" in pl and "peer" in pl:
            return json.dumps({
                "response_type": "ack",
                "payload": {},
                "local_decision": {},
            })
        if "coordinate" in pl or "realloc" in pl:
            return json.dumps({"action": "reallocate", "status": "ok"})
        return json.dumps({"status": "ack"})

    @staticmethod
    def _sanitize_preview(raw: str | None, max_len: int = 240) -> str:
        """Create a bounded single-line preview with secret patterns redacted."""
        if not raw:
            return ""
        text = re.sub(r"nvapi-[A-Za-z0-9_\-]+", "nvapi-***", str(raw))
        text = re.sub(r"sk-[A-Za-z0-9_\-]+", "sk-***", text)
        text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "Bearer ***", text)
        text = " ".join(text.split())
        if len(text) > max_len:
            return text[: max_len - 3] + "..."
        return text

    @staticmethod
    def _looks_truncated_json(text: str) -> bool:
        """Detect an unclosed JSON container or unterminated string literal."""
        stack: list[str] = []
        in_string = False
        escape = False
        saw_opener = False
        for ch in text:
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                if saw_opener:
                    in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                saw_opener = True
                stack.append("}")
            elif ch == "[":
                saw_opener = True
                stack.append("]")
            elif ch in ("}", "]"):
                if stack and stack[-1] == ch:
                    stack.pop()
        return saw_opener and (in_string or bool(stack))

    @classmethod
    def _scan_json_candidates(cls, text: str) -> list[Any]:
        """Extract complete top-level JSON objects/arrays via JSONDecoder without greedy brace slicing."""
        decoder = json.JSONDecoder()
        candidates: list[Any] = []
        idx = 0
        n = len(text)
        while idx < n:
            ch = text[idx]
            if ch in ("{", "["):
                try:
                    obj, end_idx = decoder.raw_decode(text, idx)
                    candidates.append(obj)
                    idx = end_idx
                    continue
                except json.JSONDecodeError:
                    pass
            idx += 1
        return candidates

    @classmethod
    def _parse_structured_json(
        cls,
        raw: str | None,
        *,
        expected_key: str | None = None,
    ) -> tuple[Any | None, str | None]:
        """Parse structured JSON from raw model output (direct JSON, markdown fence, or unambiguous text)."""
        if not isinstance(raw, str) or not raw.strip():
            return None, "empty_response"
        text = raw.strip()

        # 1. Exact JSON payload
        try:
            return json.loads(text), None
        except json.JSONDecodeError:
            pass

        # 2. Markdown code fences (```json ... ``` or ``` ... ```)
        fence_candidates: list[Any] = []
        for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
            block = match.group(1).strip()
            if not block:
                continue
            try:
                fence_candidates.append(json.loads(block))
            except json.JSONDecodeError:
                fence_candidates.extend(cls._scan_json_candidates(block))

        if fence_candidates:
            if len(fence_candidates) == 1:
                return fence_candidates[0], None
            if expected_key:
                matching = [c for c in fence_candidates if isinstance(c, dict) and expected_key in c]
                if len(matching) == 1:
                    return matching[0], None
                if len(matching) > 1:
                    return None, f"ambiguous_multiple_json_blocks:{len(matching)}"
            return None, f"ambiguous_multiple_json_blocks:{len(fence_candidates)}"

        # 3. Non-greedy scan outside fences (ignores unrelated prose like {note})
        text_candidates = cls._scan_json_candidates(text)
        if len(text_candidates) == 1:
            return text_candidates[0], None
        if len(text_candidates) > 1:
            if expected_key:
                matching = [c for c in text_candidates if isinstance(c, dict) and expected_key in c]
                if len(matching) == 1:
                    return matching[0], None
                if len(matching) > 1:
                    return None, f"ambiguous_multiple_json_blocks:{len(matching)}"
            return None, f"ambiguous_multiple_json_blocks:{len(text_candidates)}"

        if cls._looks_truncated_json(text):
            return None, "truncated_json"
        return None, "malformed_or_missing_json"

    @staticmethod
    def _validate_assignments_schema(
        parsed: Any,
        valid_agent_ids: set[str],
        valid_subtask_ids: set[str],
    ) -> tuple[dict[str, list[str]] | None, str | None]:
        """Strictly validate {'assignments': {<subtask_id>: [<agent_id>, ...]}} schema & IDs."""
        if not isinstance(parsed, dict):
            return None, f"root_not_object:{type(parsed).__name__}"
        if "assignments" not in parsed:
            return None, f"missing_required_key:assignments(keys={sorted(map(str, parsed.keys()))[:6]})"
        raw_map = parsed["assignments"]
        if not isinstance(raw_map, dict):
            return None, f"invalid_type:assignments:{type(raw_map).__name__}"
        if valid_subtask_ids and not raw_map:
            return None, "empty_assignments"

        validated: dict[str, list[str]] = {}
        unknown_subtasks: list[str] = []
        unknown_agents: list[str] = []
        for sid, raw_agents in raw_map.items():
            if not isinstance(sid, str) or not sid.strip():
                return None, f"invalid_subtask_key_type:{type(sid).__name__}"
            sid_clean = sid.strip()
            if valid_subtask_ids and sid_clean not in valid_subtask_ids:
                unknown_subtasks.append(sid_clean)
                continue
            if not isinstance(raw_agents, list):
                return None, f"invalid_assignment_value_type:{sid_clean}:{type(raw_agents).__name__}"
            cleaned: list[str] = []
            seen: set[str] = set()
            for aid in raw_agents:
                if not isinstance(aid, str) or not aid.strip():
                    return None, f"invalid_agent_id_type:{sid_clean}:{type(aid).__name__}"
                aid_clean = aid.strip()
                if valid_agent_ids and aid_clean not in valid_agent_ids:
                    unknown_agents.append(aid_clean)
                    continue
                if aid_clean not in seen:
                    seen.add(aid_clean)
                    cleaned.append(aid_clean)
            validated[sid_clean] = cleaned

        if unknown_subtasks:
            return None, f"unknown_subtask_ids:{sorted(set(unknown_subtasks))[:8]}"
        if unknown_agents:
            return None, f"unknown_agent_ids:{sorted(set(unknown_agents))[:8]}"
        if valid_subtask_ids and not validated:
            return None, "empty_validated_assignments"
        return validated, None

    @staticmethod
    def _validate_coalitions_schema(
        parsed: Any,
        valid_agent_ids: set[str],
    ) -> tuple[list[dict[str, Any]] | None, str | None]:
        """Strictly validate {'coalitions': [{'coalition_id': int, 'members': [<agent_id>, ...]}]}."""
        if not isinstance(parsed, dict):
            return None, f"root_not_object:{type(parsed).__name__}"
        if "coalitions" not in parsed:
            return None, f"missing_required_key:coalitions(keys={sorted(map(str, parsed.keys()))[:6]})"
        raw_list = parsed["coalitions"]
        if not isinstance(raw_list, list):
            return None, f"invalid_type:coalitions:{type(raw_list).__name__}"
        if valid_agent_ids and not raw_list:
            return None, "empty_coalitions"

        validated: list[dict[str, Any]] = []
        unknown_agents: list[str] = []
        for idx, entry in enumerate(raw_list):
            if not isinstance(entry, dict):
                return None, f"coalition_entry_not_object:index={idx}:{type(entry).__name__}"
            if "coalition_id" not in entry:
                return None, f"missing_required_key:coalition_id(index={idx})"
            cid = entry["coalition_id"]
            if not isinstance(cid, int) or isinstance(cid, bool):
                return None, f"invalid_type:coalition_id(index={idx}):{type(cid).__name__}"
            if "members" not in entry:
                return None, f"missing_required_key:members(coalition_id={cid})"
            members = entry["members"]
            if not isinstance(members, list) or not members:
                return None, f"invalid_or_empty_members:coalition_id={cid}"
            clean_members: list[str] = []
            seen_in_coalition: set[str] = set()
            for mid in members:
                if not isinstance(mid, str) or not mid.strip():
                    return None, f"invalid_member_type:coalition_id={cid}:{type(mid).__name__}"
                mid_clean = mid.strip()
                if valid_agent_ids and mid_clean not in valid_agent_ids:
                    unknown_agents.append(mid_clean)
                    continue
                if mid_clean in seen_in_coalition:
                    return None, f"duplicate_member_in_coalition:{cid}:{mid_clean}"
                seen_in_coalition.add(mid_clean)
                clean_members.append(mid_clean)
            validated.append({"coalition_id": cid, "members": clean_members})

        if unknown_agents:
            return None, f"unknown_agent_ids:{sorted(set(unknown_agents))[:8]}"
        if valid_agent_ids and not validated:
            return None, "empty_validated_coalitions"
        return validated, None

    @staticmethod
    def _validate_reallocate_schema(
        parsed: Any,
        valid_agent_ids: set[str],
        valid_subtask_ids: set[str],
        *,
        expected_coalition_ids: set[int] | None = None,
        distance_matrix: list[list[float]] | None = None,
        cqi_matrix: list[list[float]] | None = None,
        agent_order: list[str] | None = None,
        c1: float = 50.0,
        gamma_min: float = 0.3,
        require_subtasks: bool = True,
        require_nonempty_subtasks_coverage: bool = False,
    ) -> tuple[list[dict[str, Any]] | None, str | None]:
        """Strictly validate post-switch reallocation JSON, IDs, consistency, and Gamma_k >= gamma_min."""
        if not isinstance(parsed, dict):
            return None, f"root_not_object:{type(parsed).__name__}"
        if "coalitions" not in parsed:
            return None, f"missing_required_key:coalitions(keys={sorted(map(str, parsed.keys()))[:6]})"
        raw_list = parsed["coalitions"]
        if not isinstance(raw_list, list):
            return None, f"invalid_type:coalitions:{type(raw_list).__name__}"
        if valid_agent_ids and not raw_list:
            return None, "empty_coalitions"

        psi_matrix: np.ndarray | None = None
        order_map: dict[str, int] = {}
        if distance_matrix and cqi_matrix and agent_order:
            n = len(agent_order)
            if (
                len(distance_matrix) == n
                and len(cqi_matrix) == n
                and all(isinstance(row, (list, tuple)) and len(row) == n for row in distance_matrix)
                and all(isinstance(row, (list, tuple)) and len(row) == n for row in cqi_matrix)
            ):
                from src.coalition.feasibility import build_psi_matrix, coalition_feasibility_score

                d_arr = np.asarray(distance_matrix, dtype=float)
                q_arr = np.asarray(cqi_matrix, dtype=float)
                psi_matrix = build_psi_matrix(d_arr, q_arr, float(c1))
                order_map = {aid: i for i, aid in enumerate(agent_order)}

        validated: list[dict[str, Any]] = []
        seen_cids: set[int] = set()
        seen_agents_global: set[str] = set()
        seen_subtasks_global: set[str] = set()
        unknown_agents: list[str] = []
        unknown_subtasks: list[str] = []

        for idx, entry in enumerate(raw_list):
            if not isinstance(entry, dict):
                return None, f"coalition_entry_not_object:index={idx}:{type(entry).__name__}"
            if "coalition_id" not in entry:
                return None, f"missing_required_key:coalition_id(index={idx})"
            cid = entry["coalition_id"]
            if not isinstance(cid, int) or isinstance(cid, bool):
                return None, f"invalid_type:coalition_id(index={idx}):{type(cid).__name__}"
            if cid < 0:
                return None, f"negative_coalition_id:{cid}"
            if cid in seen_cids:
                return None, f"duplicate_coalition_id:{cid}"
            if expected_coalition_ids and cid not in expected_coalition_ids:
                return None, f"unexpected_coalition_id:{cid}(expected={sorted(expected_coalition_ids)})"
            seen_cids.add(cid)

            if "members" not in entry:
                return None, f"missing_required_key:members(coalition_id={cid})"
            members = entry["members"]
            if not isinstance(members, list) or not members:
                return None, f"invalid_or_empty_members:coalition_id={cid}"

            clean_members: list[str] = []
            seen_in_coalition: set[str] = set()
            for mid in members:
                if not isinstance(mid, str) or not mid.strip():
                    return None, f"invalid_member_type:coalition_id={cid}:{type(mid).__name__}"
                mid_clean = mid.strip()
                if valid_agent_ids and mid_clean not in valid_agent_ids:
                    unknown_agents.append(mid_clean)
                    continue
                if mid_clean in seen_in_coalition:
                    return None, f"duplicate_member_in_coalition:{cid}:{mid_clean}"
                if mid_clean in seen_agents_global:
                    return None, f"agent_in_multiple_coalitions:{mid_clean}"
                seen_in_coalition.add(mid_clean)
                seen_agents_global.add(mid_clean)
                clean_members.append(mid_clean)

            clean_subtasks: list[str] | None = None
            if require_subtasks and "subtasks" not in entry:
                return None, f"missing_required_key:subtasks(coalition_id={cid})"
            if "subtasks" in entry:
                raw_st = entry["subtasks"]
                if not isinstance(raw_st, list):
                    return None, f"invalid_type:subtasks(coalition_id={cid}):{type(raw_st).__name__}"
                clean_subtasks = []
                seen_st_in_coalition: set[str] = set()
                for sid in raw_st:
                    if not isinstance(sid, str) or not sid.strip():
                        return None, f"invalid_subtask_type:coalition_id={cid}:{type(sid).__name__}"
                    sid_clean = sid.strip()
                    if sid_clean not in valid_subtask_ids:
                        unknown_subtasks.append(sid_clean)
                        continue
                    if sid_clean in seen_st_in_coalition:
                        return None, f"duplicate_subtask_in_coalition:{cid}:{sid_clean}"
                    if sid_clean in seen_subtasks_global:
                        return None, f"subtask_in_multiple_coalitions:{sid_clean}"
                    seen_st_in_coalition.add(sid_clean)
                    seen_subtasks_global.add(sid_clean)
                    clean_subtasks.append(sid_clean)

            clean_assignments: dict[str, list[str]] | None = None
            if "assignments" in entry:
                raw_assign = entry["assignments"]
                if not isinstance(raw_assign, dict):
                    return None, f"invalid_type:assignments(coalition_id={cid}):{type(raw_assign).__name__}"
                clean_assignments = {}
                for asid, aagents in raw_assign.items():
                    if not isinstance(asid, str) or not asid.strip():
                        return None, f"invalid_assignment_subtask_type:coalition_id={cid}"
                    asid_clean = asid.strip()
                    if asid_clean not in valid_subtask_ids:
                        unknown_subtasks.append(asid_clean)
                        continue
                    if clean_subtasks is not None and asid_clean not in clean_subtasks:
                        return None, f"assignment_subtask_not_in_coalition_subtasks:{cid}:{asid_clean}"
                    if not isinstance(aagents, list) or not aagents:
                        return None, f"invalid_or_empty_assignment_agents:{cid}:{asid_clean}"
                    clean_aa: list[str] = []
                    for aa in aagents:
                        if not isinstance(aa, str) or not aa.strip():
                            return None, f"invalid_assignment_agent_type:{cid}:{asid_clean}"
                        aa_clean = aa.strip()
                        if valid_agent_ids and aa_clean not in valid_agent_ids:
                            unknown_agents.append(aa_clean)
                            continue
                        if aa_clean not in seen_in_coalition:
                            return None, f"assignment_agent_not_in_coalition_members:{cid}:{asid_clean}:{aa_clean}"
                        if aa_clean not in clean_aa:
                            clean_aa.append(aa_clean)
                    clean_assignments[asid_clean] = clean_aa

            if (
                not unknown_agents
                and psi_matrix is not None
                and len(clean_members) >= 2
                and all(m in order_map for m in clean_members)
            ):
                gamma_k = coalition_feasibility_score([order_map[m] for m in clean_members], psi_matrix)
                if gamma_k + 1e-9 < float(gamma_min):
                    return (
                        None,
                        f"gamma_constraint_violated:coalition_id={cid}:gamma={gamma_k:.3f}<gamma_min={float(gamma_min):.3f}",
                    )

            out_entry: dict[str, Any] = {"coalition_id": cid, "members": clean_members}
            if clean_subtasks is not None:
                out_entry["subtasks"] = clean_subtasks
            if clean_assignments is not None:
                out_entry["assignments"] = clean_assignments
            validated.append(out_entry)

        if unknown_agents:
            return None, f"unknown_agent_ids:{sorted(set(unknown_agents))[:8]}"
        if unknown_subtasks:
            return None, f"unknown_subtask_ids:{sorted(set(unknown_subtasks))[:8]}"
        if valid_agent_ids and not validated:
            return None, "empty_validated_coalitions"
        if require_nonempty_subtasks_coverage and valid_subtask_ids and not seen_subtasks_global:
            return None, "no_remaining_subtasks_assigned"
        return validated, None

    def _record_structured_event(
        self,
        *,
        operation: str,
        api_attempts: int,
        retry_count: int,
        parse_ok: bool,
        validation_ok: bool,
        fallback_count: int,
        failure_reason: str | None,
        finish_reason: str | None,
        response_preview: str,
    ) -> dict[str, Any]:
        device_cfg = self.config.get("device", {})
        event = {
            "domain": self.node_id,
            "operation": operation,
            "simulation_step": int(getattr(self, "current_step", 0)),
            "provider": str(device_cfg.get("provider", "vllm")),
            "model": str(device_cfg.get("model", "unknown")),
            "api_attempts": int(api_attempts),
            "retry_count": int(retry_count),
            "parse_ok": bool(parse_ok),
            "validation_ok": bool(validation_ok),
            "fallback_count": int(fallback_count),
            "failure_reason": failure_reason,
            "finish_reason": finish_reason,
            "response_preview": response_preview,
        }
        self.usage.structured_events.append(event)
        if os.environ.get("DACA_DEVICE_LLM_DEBUG") == "1" or fallback_count > 0 or retry_count > 0:
            try:
                debug_path = Path(os.environ.get("DACA_DEVICE_LLM_DEBUG_LOG", str(project_root() / "logs" / "device_llm_structured_debug.log")))
                debug_path.parent.mkdir(parents=True, exist_ok=True)
                with open(debug_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
            except Exception:
                pass
        return event

    def _execute_structured_request(
        self,
        *,
        operation: str,
        caller: str,
        prompt: str,
        expected_key: str,
        schema_hint: str,
        validator: Any,
        fallback_fn: Any,
    ) -> Any:
        """Execute structured device LLM call with schema validation, bounded real retries, and strict enforcement."""
        use_mock = bool(self.config.get("use_mock", True))
        if use_mock:
            raw = self.complete(prompt, caller=caller)
            parsed, parse_err = self._parse_structured_json(raw, expected_key=expected_key)
            if parse_err is None:
                validated, val_err = validator(parsed)
                if val_err is None:
                    self.usage.structured_provider_successes += 1
                    self._record_structured_event(
                        operation=operation,
                        api_attempts=1,
                        retry_count=0,
                        parse_ok=True,
                        validation_ok=True,
                        fallback_count=0,
                        failure_reason=None,
                        finish_reason=None,
                        response_preview=self._sanitize_preview(raw),
                    )
                    return validated
                last_err = f"schema_error:{val_err}"
            else:
                last_err = f"parse_error:{parse_err}"
            self._record_structured_event(
                operation=operation,
                api_attempts=1,
                retry_count=0,
                parse_ok=(parse_err is None),
                validation_ok=False,
                fallback_count=0,
                failure_reason=last_err,
                finish_reason=None,
                response_preview=self._sanitize_preview(raw),
            )
            return fallback_fn()

        device_cfg = self.config.get("device", {})
        max_retries = max(0, int(device_cfg.get("structured_max_retries", self.max_structured_retries)))
        max_attempts = 1 + max_retries
        configured_tokens = int(device_cfg.get("structured_max_tokens", device_cfg.get("max_tokens", 512)))
        structured_max_tokens = max(512, configured_tokens)
        allow_fallback = float(self.config.get("max_fallback_rate", 0.0)) > 0.0

        cur_prompt = prompt
        last_raw = ""
        last_err = "unknown_error"
        last_finish_reason: str | None = None
        last_parse_ok = False

        for attempt in range(max_attempts):
            tokens_before = int(self.usage.total_tokens)
            raw = self.complete(
                cur_prompt,
                caller=caller,
                json_mode=True,
                system_prompt="You are a strict JSON planner. Output only a single valid JSON object matching the schema.",
                max_tokens_override=structured_max_tokens,
            )
            if attempt > 0:
                self.usage.retried_calls += 1
                self.usage.structured_retries += 1
                self.usage.retry_tokens += max(0, int(self.usage.total_tokens) - tokens_before)

            last_raw = raw
            last_finish_reason = getattr(self, "_last_vllm_finish_reason", None)
            parsed, parse_err = self._parse_structured_json(raw, expected_key=expected_key)
            if parse_err is not None:
                last_parse_ok = False
                last_err = f"parse_error:{parse_err}"
                if last_finish_reason == "length":
                    last_err = f"{last_err}(finish_reason=length)"
            else:
                last_parse_ok = True
                validated, val_err = validator(parsed)
                if val_err is None:
                    self._record_structured_event(
                        operation=operation,
                        api_attempts=attempt + 1,
                        retry_count=attempt,
                        parse_ok=True,
                        validation_ok=True,
                        fallback_count=0,
                        failure_reason=None,
                        finish_reason=last_finish_reason,
                        response_preview=self._sanitize_preview(raw),
                    )
                    self.usage.structured_provider_successes += 1
                    return validated
                last_err = f"schema_error:{val_err}"

            if attempt + 1 < max_attempts:
                preview = self._sanitize_preview(raw)
                print(
                    f"[DEVICE-STRUCTURED-RETRY] domain={self.node_id} op={operation} "
                    f"attempt={attempt + 1}/{max_attempts} reason={last_err} preview={preview!r}"
                )
                cur_prompt = (
                    f"{prompt}\n\n"
                    "[CORRECTION REQUIRED - PREVIOUS RESPONSE FAILED VALIDATION]\n"
                    f"Validation error: {last_err}\n"
                    f"Previous invalid output preview: {preview}\n"
                    f"{schema_hint}\n"
                    "Return ONLY a single raw JSON object with no markdown fences and no extra text."
                )

        # Retries exhausted
        preview = self._sanitize_preview(last_raw)
        retries_used = max_attempts - 1
        self.usage.fallback_responses += 1
        self.usage.structured_failures += 1
        if operation == "decompose":
            self.usage.decompose_fallbacks += 1
        elif operation == "form_coalitions":
            self.usage.form_coalitions_fallbacks += 1
        elif operation == "reallocate_remaining":
            self.usage.reallocate_fallbacks += 1
        self.usage.operation_fallbacks[operation] = self.usage.operation_fallbacks.get(operation, 0) + 1

        self._record_structured_event(
            operation=operation,
            api_attempts=max_attempts,
            retry_count=retries_used,
            parse_ok=last_parse_ok,
            validation_ok=False,
            fallback_count=1,
            failure_reason=last_err,
            finish_reason=last_finish_reason,
            response_preview=preview,
        )
        print(
            f"[DEVICE-STRUCTURED-FAIL] domain={self.node_id} op={operation} "
            f"step={getattr(self, 'current_step', 0)} retries={retries_used} "
            f"reason={last_err} preview={preview!r}"
        )

        if not allow_fallback:
            report = FailureReport(
                experiment_status="FAILED",
                failure_reason=f"DeviceStructuredOutputInvalid:{operation}:{last_err}",
                provider=str(device_cfg.get("provider", "vllm")),
                model=str(device_cfg.get("model", "unknown")),
                simulation_step=int(getattr(self, "current_step", 0)),
                retry_count=retries_used,
                exception_type="StructuredOutputValidationError",
                domain=self.node_id,
                operation=operation,
                response_preview=preview,
            )
            report.log()
            report.persist()
            raise ExperimentFailed(report)

        return fallback_fn()

    def decompose(
        self,
        instruction: str,
        agents: list[dict],
        subtasks: list[dict],
        distance_matrix: list[list[float]] | None = None,
    ) -> dict[str, list[str]]:
        """Device-level task decomposition for decentralized mode."""
        agent_ids = [self._agent_id(a) for a in agents if self._agent_id(a)]
        subtask_ids = [
            str(s.get("id", s.get("subtask_id", "")))
            for s in subtasks
            if s.get("id") or s.get("subtask_id")
        ]
        first_agent = agent_ids[0] if agent_ids else "uav_0"
        first_subtask = subtask_ids[0] if subtask_ids else "T_0"

        if self.config.get("use_mock", True):
            # Preserve exact prompt token accounting for deterministic mock golden baseline.
            mock_prompt = (
                f"Decompose subtask assignments locally for domain {self.node_id}.\n"
                f"Instruction: {instruction}\n"
                f"Agents: {json.dumps(agents)}\n"
                f"Subtasks: {json.dumps(subtasks)}\n"
                f"Distance matrix: {json.dumps(distance_matrix or [])}\n"
                f'Return JSON ONLY: {{"assignments": {{"T_0": ["{first_agent}"], ...}}}}. '
                'Use only exact "id" strings listed.'
            )
            self.usage.structured_requests += 1
            self.usage.decompose_requests += 1
            return self._execute_structured_request(
                operation="decompose",
                caller="device_decompose",
                prompt=mock_prompt,
                expected_key="assignments",
                schema_hint="",
                validator=lambda p: self._validate_assignments_schema(p, set(agent_ids), set(subtask_ids)),
                fallback_fn=lambda: self._mock_assignments_from_inputs(agents, subtasks),
            )

        compact_agents = [
            {
                "id": self._agent_id(a),
                "type": a.get("type", a.get("agent_type")),
                "skills": a.get("skills", []),
                "pos": a.get("pos", a.get("position")),
            }
            for a in agents
        ]
        compact_subtasks = [
            {
                "id": str(s.get("id", s.get("subtask_id", ""))),
                "skills": s.get("skills", s.get("required_skills", [])),
                "target": s.get("target"),
            }
            for s in subtasks
        ]
        dist_line = f"Distance matrix: {json.dumps(distance_matrix)}\n" if distance_matrix else ""
        schema_hint = (
            f"Valid Subtask IDs: {json.dumps(subtask_ids)}\n"
            f"Valid Agent IDs: {json.dumps(agent_ids)}\n"
            f'Expected exact JSON schema: {{"assignments": {{"{first_subtask}": ["{first_agent}"]}}}}\n'
            "- Top-level key MUST be \"assignments\" (object mapping subtask ID -> list of agent IDs).\n"
            "- Use ONLY exact subtask IDs from Valid Subtask IDs and exact agent IDs from Valid Agent IDs."
        )
        prompt = (
            f"Decompose subtask assignments locally for domain {self.node_id}.\n"
            f"Instruction: {instruction}\n"
            f"Agents: {json.dumps(compact_agents)}\n"
            f"Subtasks: {json.dumps(compact_subtasks)}\n"
            f"{dist_line}"
            f"{schema_hint}\n"
            "Return ONLY valid JSON with no markdown and no explanation."
        )
        self.usage.structured_requests += 1
        self.usage.decompose_requests += 1
        return self._execute_structured_request(
            operation="decompose",
            caller="device_decompose",
            prompt=prompt,
            expected_key="assignments",
            schema_hint=schema_hint,
            validator=lambda p: self._validate_assignments_schema(p, set(agent_ids), set(subtask_ids)),
            fallback_fn=lambda: self._mock_assignments_from_inputs(agents, subtasks),
        )

    def form_coalitions(
        self,
        subtasks: list[dict],
        agents: list[dict],
        distance_matrix: list[list[float]] | None = None,
        cqi_matrix: list[list[float]] | None = None,
    ) -> list[dict]:
        """Device-level coalition formation for decentralized mode."""
        agent_ids = [self._agent_id(a) for a in agents if self._agent_id(a)]

        if self.config.get("use_mock", True):
            # Preserve exact prompt token accounting for deterministic mock golden baseline.
            mock_prompt = (
                f"Form agent coalitions locally for domain {self.node_id}.\n"
                f"Subtasks: {json.dumps(subtasks)}\n"
                f"Agents: {json.dumps(agents)}\n"
                f"Distance matrix: {json.dumps(distance_matrix or [])}\n"
                f"CQI matrix: {json.dumps(cqi_matrix or [])}\n"
                'Return JSON ONLY: {"coalitions": [{"coalition_id": 0, "members": ["uav_1"]}, ...]}'
            )
            self.usage.structured_requests += 1
            self.usage.form_coalitions_requests += 1
            return self._execute_structured_request(
                operation="form_coalitions",
                caller="device_form_coalitions",
                prompt=mock_prompt,
                expected_key="coalitions",
                schema_hint="",
                validator=lambda p: self._validate_coalitions_schema(p, set(agent_ids)),
                fallback_fn=lambda: self._mock_coalitions_from_inputs(agents),
            )

        ex_members = agent_ids[:2] if len(agent_ids) >= 2 else (agent_ids or ["uav_0"])
        compact_agents = [
            {
                "id": self._agent_id(a),
                "type": a.get("type", a.get("agent_type")),
                "skills": a.get("skills", []),
            }
            for a in agents
        ]
        compact_subtasks = [
            {
                "id": str(s.get("id", s.get("subtask_id", ""))),
                "skills": s.get("skills", s.get("required_skills", [])),
            }
            for s in subtasks
        ]
        dist_line = f"Distance matrix: {json.dumps(distance_matrix)}\n" if distance_matrix else ""
        cqi_line = f"CQI matrix: {json.dumps(cqi_matrix)}\n" if cqi_matrix else ""
        schema_hint = (
            f"Valid Agent IDs: {json.dumps(agent_ids)}\n"
            f'Expected exact JSON schema: {{"coalitions": [{{"coalition_id": 0, "members": {json.dumps(ex_members)}}}]}}\n'
            "- Top-level key MUST be \"coalitions\" (non-empty list of objects).\n"
            "- Each object MUST have integer \"coalition_id\" and non-empty list \"members\" from Valid Agent IDs."
        )
        prompt = (
            f"Form agent coalitions locally for domain {self.node_id}.\n"
            f"Subtasks: {json.dumps(compact_subtasks)}\n"
            f"Agents: {json.dumps(compact_agents)}\n"
            f"{dist_line}"
            f"{cqi_line}"
            f"{schema_hint}\n"
            "Return ONLY valid JSON with no markdown and no explanation."
        )
        self.usage.structured_requests += 1
        self.usage.form_coalitions_requests += 1
        return self._execute_structured_request(
            operation="form_coalitions",
            caller="device_form_coalitions",
            prompt=prompt,
            expected_key="coalitions",
            schema_hint=schema_hint,
            validator=lambda p: self._validate_coalitions_schema(p, set(agent_ids)),
            fallback_fn=lambda: self._mock_coalitions_from_inputs(agents),
        )

    def _parse_json_response(self, raw: str) -> dict[str, Any]:
        parsed, err = self._parse_structured_json(raw)
        if err is None and isinstance(parsed, dict):
            return parsed
        return {}

    def _observations_payload(
        self, scope: list[str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Per-agent observations for robots managed by this domain.
        If `scope` is given, restrict to those agent IDs only (used to keep
        a coalition's prompt limited to its own members instead of every
        agent this domain LLM manages)."""
        managed = scope if scope else (
            self.managed_agent_ids or list(self.node_state.local_observations.keys())
        )
        if not managed:
            managed = [self.node_id]
        return {
            aid: dict(self.node_state.local_observations.get(aid, {}))
            for aid in managed
        }

    def _observations_json(self) -> str:
        return json.dumps(self._observations_payload())

    def update_local_state(
        self,
        local_observation: dict[str, Any] | None = None,
        local_observations: dict[str, dict[str, Any]] | None = None,
        current_task: str | None = None,
        shared_plan_version: int = 0,
    ) -> None:
        """Refresh domain state from per-agent or fleet-level observations."""
        if local_observations:
            for aid, obs in local_observations.items():
                if not self.managed_agent_ids or aid in self.managed_agent_ids:
                    self.node_state.local_observations[aid] = obs
        elif local_observation:
            agent_id = str(
                local_observation.get(
                    "agent_id",
                    self.managed_agent_ids[0] if self.managed_agent_ids else self.node_id,
                )
            )
            self.node_state.local_observations[agent_id] = local_observation
            self.node_state.local_observation = local_observation
        if current_task is not None:
            self.node_state.current_task = current_task
        self.node_state.shared_plan_version = shared_plan_version

    def update_from_fleet_observations(
        self,
        fleet_observations: dict[str, dict[str, Any]],
        shared_plan_version: int = 0,
    ) -> None:
        """Pull observations for all managed agents from a fleet-wide obs map."""
        for aid in self.managed_agent_ids:
            if aid in fleet_observations:
                self.node_state.local_observations[aid] = fleet_observations[aid]
        self.node_state.shared_plan_version = shared_plan_version

    def plan_local(
        self,
        coalition_id: int,
        coalition_members: list[str],
        shared_plan: SharedPlan,
        neighbor_messages: list[PeerMessage],
        coalition_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Domain leader/member generates a plan for its managed agents."""
        from src.llm.prompts import format_prompt

        domain_members = [m for m in coalition_members if m in self.managed_agent_ids]
        obs_payload = self._observations_payload(scope=domain_members)
        subtasks_assigned = coalition_state.get("subtasks", [])
        print("\nDEVICE LLM CALLED")
        print(f"- coalition id: {coalition_id}")
        print(f"- participating agents: {coalition_members}")
        print(f"- subtask: {subtasks_assigned}\n")
        try:
            prompt = format_prompt(
                "plan_local",
                node_id=self.node_id,
                coalition_id=str(coalition_id),
                local_observation=json.dumps(obs_payload),
                coalition_members=json.dumps(coalition_members),
                shared_plan_version=str(shared_plan.version),
                shared_plan=json.dumps(shared_plan.to_dict()),
                neighbor_messages=json.dumps([m.to_dict() for m in neighbor_messages]),
                coalition_state=json.dumps({
                    **coalition_state,
                    "domain_id": self.node_id,
                    "managed_agent_ids": self.managed_agent_ids,
                    "domain_members": domain_members,
                    
                }),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Plan locally for coalition {coalition_id} as domain {self.node_id}.\n"
                f"Managed agents: {self.managed_agent_ids}\n"
                f"Coalition members: {coalition_members}\n"
                "Return JSON plan_local response."
            )

        obs_json_len = len(json.dumps(obs_payload))
        shared_plan_len = len(json.dumps(shared_plan.to_dict()))
        neighbor_msgs_len = len(json.dumps([m.to_dict() for m in neighbor_messages]))
        print("=" * 70)
        print(f"[PLAN_LOCAL] domain={self.node_id} coalition={coalition_id} "
              f"members={len(coalition_members)} managed_agents={len(self.managed_agent_ids)}")
        print(f"  local_observations chars = {obs_json_len} (embedded once)")
        print(f"  shared_plan chars        = {shared_plan_len}")
        print(f"  neighbor_messages chars  = {neighbor_msgs_len} "
              f"(count={len(neighbor_messages)})")
        print(f"  TOTAL prompt length      = {len(prompt)} chars")
        print(f"  Approx tokens            = {len(prompt)//4}")
        print("=" * 70)

        raw = self.complete(prompt, caller="plan_local", coalition_id=coalition_id)
        result = self._parse_json_response(raw)
        if "assignments" in result:
            self.node_state.belief_state["last_plan"] = result
            self.node_state.shared_plan = result.get("merged_plan", result)
        return result

    def review_peer_plan(
        self,
        peer_id: str,
        peer_plan: dict[str, Any],
        shared_plan_version: int,
    ) -> dict[str, Any]:
        """Review a plan proposed by another Device LLM domain."""
        from src.llm.prompts import format_prompt

        try:
            prompt = format_prompt(
                "review_peer_plan",
                node_id=self.node_id,
                peer_id=peer_id,
                peer_plan=json.dumps(peer_plan),
                local_observation=self._observations_json(),
                shared_plan_version=str(shared_plan_version),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Review peer plan from domain {peer_id} as domain {self.node_id}.\n"
                f"Managed agents: {self.managed_agent_ids}\n"
                f"Plan: {json.dumps(peer_plan)}\n"
                'Return JSON: {{"approved": true, "revision": {{}}}}'
            )
        raw = self.complete(prompt, caller="review_peer_plan", coalition_id=shared_plan_version)
        result = self._parse_json_response(raw)
        self.node_state.neighbor_plans[peer_id] = peer_plan
        return result

    def merge_peer_plan(
        self,
        coalition_id: int,
        leader_plan: dict[str, Any],
        peer_reviews: list[dict[str, Any]],
        shared_plan_version: int,
    ) -> dict[str, Any]:
        """Merge leader domain plan with peer domain reviews."""
        from src.llm.prompts import format_prompt

        try:
            prompt = format_prompt(
                "merge_peer_plan",
                node_id=self.node_id,
                coalition_id=str(coalition_id),
                leader_plan=json.dumps(leader_plan),
                peer_reviews=json.dumps(peer_reviews),
                shared_plan_version=str(shared_plan_version),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Merge plans for coalition {coalition_id} at domain {self.node_id}.\n"
                f"Leader: {json.dumps(leader_plan)}\n"
                f"Reviews: {json.dumps(peer_reviews)}"
            )
        raw = self.complete(prompt, caller="merge_peer_plan", coalition_id=coalition_id)
        result = self._parse_json_response(raw)
        merged = result.get("merged_plan", result)
        if merged:
            self.node_state.shared_plan = merged
        return result

    def respond_to_peer(
        self,
        peer_id: str,
        message_type: str,
        payload: dict[str, Any],
        shared_plan_version: int,
    ) -> dict[str, Any]:
        """Generate a domain-level response to an incoming peer message."""
        from src.llm.prompts import format_prompt

        try:
            prompt = format_prompt(
                "respond_to_peer",
                node_id=self.node_id,
                peer_id=peer_id,
                message_type=message_type,
                payload=json.dumps(payload),
                local_observation=self._observations_json(),
                shared_plan_version=str(shared_plan_version),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Domain {self.node_id} responds to domain {peer_id} "
                f"message type {message_type}.\n"
                f"Payload: {json.dumps(payload)}"
            )
        raw = self.complete(prompt, caller="respond_to_peer", coalition_id=shared_plan_version)
        return self._parse_json_response(raw)

    def ingest_messages(self, messages: list[PeerMessage]) -> None:
        self.node_state.received_messages.extend(messages)

    def dispatch(self, coalitions: list[dict], mode: int = 0) -> dict[str, Any]:
        from src.llm.prompts import format_prompt

        try:
            prompt = format_prompt(
                "dispatch",
                node_id=self.node_id,
                mode=str(mode),
                coalitions=json.dumps(coalitions),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Dispatch agents per coalitions. Mode m={mode}.\n"
                f"Coalitions: {json.dumps(coalitions)}\n"
                "Return JSON dispatch plan."
            )
        raw = self.complete(prompt, caller="dispatch")
        result = self._parse_json_response(raw)
        return result if result else {"dispatched": True}

    def coordinate_locally(
        self, coalitions: list[dict], local_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Backward-compatible coordination; accepts per-agent or fleet obs dict."""
        if local_state and "agent_id" in local_state:
            self.update_local_state(local_observation=local_state)
        elif local_state:
            self.update_local_state(local_observations=local_state)

        from src.llm.prompts import format_prompt

        try:
            prompt = format_prompt(
                "coordinate",
                coalitions=json.dumps(coalitions),
                local_state=self._observations_json(),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                "Coordinate agents locally under decentralized mode.\n"
                f"Domain: {self.node_id}, managed: {self.managed_agent_ids}\n"
                f"Coalitions: {json.dumps(coalitions)}\n"
                f"State: {self._observations_json()}\n"
                "Return JSON coordination plan."
            )
        raw = self.complete(prompt, caller="coordinate_locally")
        result = self._parse_json_response(raw)
        return result if result else {"action": "coordinate"}

    def reallocate_remaining(
        self,
        remaining_subtasks: list[dict],
        agents: list[dict],
        distance_matrix: list[list[float]],
        cqi_matrix: list[list[float]],
        *,
        scope_to_managed: bool = True,
        expected_coalition_ids: list[int] | None = None,
        agent_order: list[str] | None = None,
        c1: float | None = None,
        gamma_min: float | None = None,
        require_nonempty_subtasks_coverage: bool = False,
    ) -> list[dict]:
        from src.llm.prompts import format_prompt
        from src.config import get_thresholds

        thresholds = get_thresholds()
        c1_val = float(c1 if c1 is not None else thresholds.get("C1", 50.0))
        gamma_min_val = float(gamma_min if gamma_min is not None else thresholds.get("gamma_min", 0.3))

        input_agent_ids = [self._agent_id(a) for a in agents if self._agent_id(a)]
        matrix_agent_order = list(agent_order) if agent_order is not None else list(input_agent_ids)

        scoped_agents = agents
        if scope_to_managed and self.managed_agent_ids:
            managed = set(self.managed_agent_ids)
            scoped_agents = [
                a
                for a in agents
                if self._agent_id(a) in managed
            ]
        scoped_agent_ids = [self._agent_id(a) for a in scoped_agents if self._agent_id(a)]
        valid_subtask_ids = [
            str(s.get("id", s.get("subtask_id", "")))
            for s in remaining_subtasks
            if s.get("id") or s.get("subtask_id")
        ]

        if self.config.get("use_mock", True):
            # Preserve exact prompt structure & token accounting for deterministic mock golden baseline.
            try:
                prompt = (
                    "You are a Device LLM performing post-switch coalition reallocation (Eq 31).\n\n"
                    f"Remaining incomplete subtasks:\n{json.dumps(remaining_subtasks)}\n\n"
                    f"Available agents:\n{json.dumps(scoped_agents)}\n\n"
                    f"Distance matrix D(t):\n{json.dumps(distance_matrix)}\n\n"
                    f"CQI matrix Q(t):\n{json.dumps(cqi_matrix)}\n\n"
                    f"Reallocate ONLY remaining subtasks. Preserve all completed work. "
                    f"Ensure Gamma_k >= Gamma_min ({gamma_min_val}) for every new coalition.\n\n"
                    "Return ONLY valid JSON:\n"
                    '{"coalitions": [{"coalition_id": 0, "members": ["agent_id"], "subtasks": ["T_j"]}, ...]}'
                )
            except Exception:
                prompt = (
                    f"Reallocate remaining subtasks for domain {self.node_id}.\n"
                    f"Available agents: {json.dumps(scoped_agents)}\n"
                    'Return JSON: {"coalitions": [...]}'
                )
            self.usage.structured_requests += 1
            self.usage.reallocate_requests += 1
            return self._execute_structured_request(
                operation="reallocate_remaining",
                caller="reallocate_remaining",
                prompt=prompt,
                expected_key="coalitions",
                schema_hint="",
                validator=lambda p: self._validate_reallocate_schema(
                    p,
                    set(scoped_agent_ids),
                    set(valid_subtask_ids),
                    require_subtasks=False,
                ),
                fallback_fn=lambda: self._mock_coalitions_from_inputs(scoped_agents),
            )

        # Real-LLM path: slice matrices cleanly to match scoped_agents if caller passed larger fleet matrices
        sliced_dist = distance_matrix
        sliced_cqi = cqi_matrix
        effective_agent_order = list(scoped_agent_ids)
        if (
            distance_matrix
            and cqi_matrix
            and len(matrix_agent_order) == len(distance_matrix)
            and len(matrix_agent_order) == len(cqi_matrix)
            and len(scoped_agent_ids) != len(matrix_agent_order)
        ):
            idx_map = {aid: idx for idx, aid in enumerate(matrix_agent_order)}
            if all(aid in idx_map for aid in scoped_agent_ids):
                sel = [idx_map[aid] for aid in scoped_agent_ids]
                sliced_dist = [[float(distance_matrix[r][c]) for c in sel] for r in sel]
                sliced_cqi = [[float(cqi_matrix[r][c]) for c in sel] for r in sel]
                effective_agent_order = list(scoped_agent_ids)
        elif (
            distance_matrix
            and cqi_matrix
            and len(matrix_agent_order) == len(distance_matrix)
            and len(matrix_agent_order) == len(cqi_matrix)
        ):
            effective_agent_order = list(matrix_agent_order)

        compact_agents = [
            {
                "id": self._agent_id(a),
                "type": a.get("type", a.get("agent_type")),
                "skills": a.get("skills", []),
            }
            for a in scoped_agents
        ]
        compact_subtasks = [
            {
                "id": str(s.get("id", s.get("subtask_id", ""))),
                "skills": s.get("skills", s.get("required_skills", [])),
                "target": s.get("target"),
            }
            for s in remaining_subtasks
        ]

        exp_cids = [int(c) for c in expected_coalition_ids] if expected_coalition_ids else []
        exp_cid_set = set(exp_cids) if exp_cids else None
        allowed_cids_desc = json.dumps(exp_cids) if exp_cids else "unique non-negative integers (0, 1, ...)"
        ex_cid = exp_cids[0] if exp_cids else 0
        ex_members = scoped_agent_ids[:2] if len(scoped_agent_ids) >= 2 else (scoped_agent_ids or ["robot_0"])
        ex_subtasks = valid_subtask_ids[:1] if valid_subtask_ids else []

        schema_hint = (
            f"Agent ID order for D(t)/Q(t): {json.dumps(effective_agent_order)}\n"
            f"Valid Coalition IDs: {allowed_cids_desc}\n"
            f"Valid Agent IDs: {json.dumps(scoped_agent_ids)}\n"
            f"Valid Remaining Subtask IDs: {json.dumps(valid_subtask_ids)}\n"
            f'Expected exact JSON schema: {{"coalitions": [{{"coalition_id": {ex_cid}, "members": {json.dumps(ex_members)}, "subtasks": {json.dumps(ex_subtasks)}}}]}}\n'
            "- Top-level key MUST be \"coalitions\" (non-empty list of objects).\n"
            "- Every coalition MUST have unique integer \"coalition_id\", non-empty \"members\" from Valid Agent IDs, and \"subtasks\" list from Valid Remaining Subtask IDs.\n"
            f"- Every coalition MUST satisfy Gamma_k >= {gamma_min_val} with C1={c1_val} (singletons always satisfy Gamma=1.0)."
        )

        try:
            prompt = format_prompt(
                "reallocate",
                remaining_subtasks=json.dumps(compact_subtasks),
                agent_id_order=json.dumps(effective_agent_order),
                agents=json.dumps(compact_agents),
                distance_matrix=json.dumps(sliced_dist),
                cqi_matrix=json.dumps(sliced_cqi),
                allowed_coalition_ids=str(allowed_cids_desc),
                valid_agent_ids=json.dumps(scoped_agent_ids),
                valid_subtask_ids=json.dumps(valid_subtask_ids),
                gamma_min=str(gamma_min_val),
                c1=str(c1_val),
                example_coalition_id=str(ex_cid),
                example_members=json.dumps(ex_members),
                example_subtasks=json.dumps(ex_subtasks),
            )
        except (FileNotFoundError, KeyError):
            prompt = (
                f"Reallocate remaining subtasks for domain {self.node_id}.\n"
                f"Remaining: {json.dumps(compact_subtasks)}\n"
                f"Agent ID order: {json.dumps(effective_agent_order)}\n"
                f"Agents: {json.dumps(compact_agents)}\n"
                f"Distance matrix D(t): {json.dumps(sliced_dist)}\n"
                f"CQI matrix Q(t): {json.dumps(sliced_cqi)}\n"
                f"{schema_hint}\n"
                "Return ONLY valid JSON with no markdown and no explanation."
            )

        self.usage.structured_requests += 1
        self.usage.reallocate_requests += 1
        return self._execute_structured_request(
            operation="reallocate_remaining",
            caller="reallocate_remaining",
            prompt=prompt,
            expected_key="coalitions",
            schema_hint=schema_hint,
            validator=lambda p: self._validate_reallocate_schema(
                p,
                set(scoped_agent_ids),
                set(valid_subtask_ids),
                expected_coalition_ids=exp_cid_set,
                distance_matrix=sliced_dist,
                cqi_matrix=sliced_cqi,
                agent_order=effective_agent_order,
                c1=c1_val,
                gamma_min=gamma_min_val,
                require_subtasks=True,
                require_nonempty_subtasks_coverage=require_nonempty_subtasks_coverage,
            ),
            fallback_fn=lambda: self._mock_coalitions_from_inputs(scoped_agents),
        )

def aggregate_device_usage(device_llms: dict[str, DeviceLLMClient]) -> DeviceLLMUsage:
    total = DeviceLLMUsage()
    for client in device_llms.values():
        total.prompt_tokens += client.usage.prompt_tokens
        total.completion_tokens += client.usage.completion_tokens
        total.total_tokens += client.usage.total_tokens
        total.tokens = total.total_tokens
        total.retry_tokens += client.usage.retry_tokens
        total.logical_requests += client.usage.logical_requests
        total.device_inference_calls += client.usage.device_inference_calls
        total.device_api_calls += client.usage.device_api_calls
        total.api_calls = total.device_api_calls
        total.successful_calls += client.usage.successful_calls
        total.failed_calls += client.usage.failed_calls
        total.retried_calls += client.usage.retried_calls
        total.cache_hits += client.usage.cache_hits
        total.llm_wait_s += client.usage.llm_wait_s
        total.device_inference_time_s += client.usage.device_inference_time_s
        total.measured_prompt_tokens += client.usage.measured_prompt_tokens
        total.measured_completion_tokens += client.usage.measured_completion_tokens
        total.measured_total_tokens += client.usage.measured_total_tokens
        total.measured_api_calls += client.usage.measured_api_calls
        total.estimated_prompt_tokens += client.usage.estimated_prompt_tokens
        total.estimated_completion_tokens += client.usage.estimated_completion_tokens
        total.estimated_total_tokens += client.usage.estimated_total_tokens
        total.estimated_api_calls += client.usage.estimated_api_calls
        total.mock_responses += client.usage.mock_responses
        total.fallback_responses += client.usage.fallback_responses
        total.provider_failures += client.usage.provider_failures
        total.structured_requests += client.usage.structured_requests
        total.structured_provider_successes += client.usage.structured_provider_successes
        total.structured_retries += client.usage.structured_retries
        total.structured_failures += client.usage.structured_failures
        total.decompose_requests += client.usage.decompose_requests
        total.decompose_fallbacks += client.usage.decompose_fallbacks
        total.form_coalitions_requests += client.usage.form_coalitions_requests
        total.form_coalitions_fallbacks += client.usage.form_coalitions_fallbacks
        total.reallocate_requests += client.usage.reallocate_requests
        total.reallocate_fallbacks += client.usage.reallocate_fallbacks
        for op, cnt in client.usage.operation_counts.items():
            total.operation_counts[op] = total.operation_counts.get(op, 0) + int(cnt)
        for op, cnt in client.usage.operation_fallbacks.items():
            total.operation_fallbacks[op] = total.operation_fallbacks.get(op, 0) + int(cnt)
        if client.usage.structured_events:
            total.structured_events.extend(client.usage.structured_events)
    non_zero_readings = [c.usage.memory_mb for c in device_llms.values() if c.usage.memory_mb > 0]
    total.memory_mb = max(non_zero_readings) if non_zero_readings else 0.0

    # Build real per-domain memory dictionaries
    device_llm_memory_mb = {
        domain: float(np.mean(client.usage.rss_delta_mb_samples)) if client.usage.rss_delta_mb_samples else 0.0
        for domain, client in device_llms.items()
    }
    device_llm_memory_peak_mb = {
        domain: float(np.max(client.usage.rss_delta_mb_samples)) if client.usage.rss_delta_mb_samples else 0.0
        for domain, client in device_llms.items()
    }
    device_llm_heap_delta_mb = {
        domain: float(np.mean(client.usage.heap_delta_mb_samples)) if client.usage.heap_delta_mb_samples else 0.0
        for domain, client in device_llms.items()
    }

    total.device_llm_memory_mb = device_llm_memory_mb
    total.device_llm_memory_peak_mb = device_llm_memory_peak_mb
    total.device_llm_heap_delta_mb = device_llm_heap_delta_mb

    total.python_heap_delta_by_device = device_llm_heap_delta_mb
    total.python_heap_delta_mb = max(device_llm_heap_delta_mb.values(), default=0.0)
    # Load proxy per device role; true per-device GPU memory isolation is not possible under a shared vLLM serving instance with continuous batching.
    total.tokens_processed_by_device = {k: c.usage.total_tokens for k, c in device_llms.items()}
    return total
