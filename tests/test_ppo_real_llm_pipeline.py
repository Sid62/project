"""Regression tests A-L for Device LLM structured outputs, bounded retries, and strict real-LLM BC/PPO."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.llm.cloud_llm_client import CloudLLMClient
from src.llm.device_llm_client import DeviceLLMClient
from src.llm.exceptions import ExperimentFailed
from src.rl.ppo_acds import bc as bc_mod


def _make_real_device_client(max_fallback_rate: float = 0.0, max_retries: int = 2) -> DeviceLLMClient:
    return DeviceLLMClient(
        node_id="uav",
        managed_agent_ids=["uav_0", "uav_1"],
        config={
            "use_mock": False,
            "cache_responses": False,
            "strict_real_llm": True,
            "max_fallback_rate": max_fallback_rate,
            "device": {
                "provider": "vllm",
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "base_url": "http://127.0.0.1:8000/v1",
                "max_tokens": 512,
                "structured_max_retries": max_retries,
                "temperature": 0.0,
            },
        },
    )


AGENTS = [
    {"id": "uav_0", "type": "uav", "skills": ["navigate", "sense"], "pos": [10.0, 10.0]},
    {"id": "vehicle_3", "type": "vehicle", "skills": ["navigate", "transport"], "pos": [20.0, 20.0]},
]
SUBTASKS = [
    {"id": "T_0", "skills": ["navigate", "sense"], "target": [30.0, 30.0]},
    {"id": "T_1", "skills": ["navigate", "transport"], "target": [40.0, 40.0]},
]


def test_A_valid_json_decompose_succeeds_no_fallback():
    """A. Valid JSON response succeeds with zero fallbacks."""
    client = _make_real_device_client()
    payload = json.dumps({"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}})
    with patch.object(client, "_vllm_call", return_value=(payload, 100, 25, 125, True)):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)
    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert client.usage.fallback_responses == 0
    assert client.usage.decompose_fallbacks == 0
    assert client.usage.structured_provider_successes == 1
    assert client.usage.structured_retries == 0


def test_B_json_inside_markdown_fences_extracted():
    """B. Valid JSON inside Markdown fences is extracted and validated cleanly."""
    client = _make_real_device_client()
    raw = 'Here is the plan:\n```json\n{"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}}\n```\n'
    with patch.object(client, "_vllm_call", return_value=(raw, 100, 30, 130, True)):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)
    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert client.usage.fallback_responses == 0


def test_C_json_with_surrounding_explanation_and_unrelated_braces():
    """C. Surrounding prose with unrelated {braces} does not break unambiguous JSON extraction."""
    client = _make_real_device_client()
    raw = (
        'Note: constraints {C_task=30} applied. Final mapping -> '
        '{"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}} '
        'Completed {ok}.'
    )
    with patch.object(client, "_vllm_call", return_value=(raw, 90, 35, 125, True)):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)
    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert client.usage.fallback_responses == 0


def test_D_invalid_and_truncated_json_triggers_bounded_real_retry_and_accounts_tokens():
    """D. Truncated/malformed JSON triggers corrective real LLM retry and accounts tokens accurately."""
    client = _make_real_device_client(max_retries=2)
    prompts_seen: list[str] = []

    def _side_effect(prompt: str):
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return ('{"assignments": {"T_0": ["uav_0"', 80, 15, 95, True)
        return (json.dumps({"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}}), 110, 25, 135, True)

    with patch.object(client, "_vllm_call", side_effect=_side_effect):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)

    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert len(prompts_seen) == 2
    assert "CORRECTION REQUIRED" in prompts_seen[1]
    assert "truncated_json" in prompts_seen[1]
    assert client.usage.device_api_calls == 2
    assert client.usage.retried_calls == 1
    assert client.usage.structured_retries == 1
    assert client.usage.retry_tokens == 135
    assert client.usage.measured_total_tokens == 230
    assert client.usage.fallback_responses == 0


def test_E_wrong_schema_rejected_and_retried():
    """E. Wrong schema (unrelated object or bad field types) is rejected and retried, never coerced."""
    client = _make_real_device_client(max_retries=2)
    responses = [
        ('{"plan": {"T_0": ["uav_0"]}}', 80, 15, 95, True),  # missing 'assignments'
        ('{"assignments": {"T_0": "uav_0"}}', 90, 15, 105, True),  # value must be list, not str
        (json.dumps({"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}}), 100, 20, 120, True),
    ]
    with patch.object(client, "_vllm_call", side_effect=responses):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)
    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert client.usage.structured_retries == 2
    assert client.usage.device_api_calls == 3
    assert client.usage.fallback_responses == 0


def test_F_and_G_unknown_agent_and_subtask_ids_rejected():
    """F & G. Unknown agent IDs and unknown subtask IDs are rejected and trigger retry."""
    client = _make_real_device_client(max_retries=2)
    bad_agent = json.dumps({"assignments": {"T_0": ["ghost_99"], "T_1": ["vehicle_3"]}})
    bad_task = json.dumps({"assignments": {"T_999": ["uav_0"]}})
    valid = json.dumps({"assignments": {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}})

    with patch.object(
        client,
        "_vllm_call",
        side_effect=[
            (bad_agent, 80, 20, 100, True),
            (bad_task, 90, 20, 110, True),
            (valid, 100, 20, 120, True),
        ],
    ):
        out = client.decompose("Deliver items", AGENTS, SUBTASKS)
    assert out == {"T_0": ["uav_0"], "T_1": ["vehicle_3"]}
    assert client.usage.structured_retries == 2
    assert client.usage.fallback_responses == 0


def test_H_retry_exhaustion_strict_fails_without_heuristic_output():
    """H. Exhausting retries in strict real mode raises ExperimentFailed and never returns heuristic output."""
    client = _make_real_device_client(max_fallback_rate=0.0, max_retries=1)
    with patch.object(
        client,
        "_vllm_call",
        return_value=('{"assignments": {"T_0": ["invented_agent_x"]}}', 80, 20, 100, True),
    ), patch.object(client, "_mock_assignments_from_inputs") as mock_fallback:
        with pytest.raises(ExperimentFailed) as exc_info:
            client.decompose("Deliver items", AGENTS, SUBTASKS)

    mock_fallback.assert_not_called()
    rep = exc_info.value.report
    assert rep.domain == "uav"
    assert rep.operation == "decompose"
    assert rep.retry_count == 1
    assert "unknown_agent_ids" in rep.failure_reason
    assert "invented_agent_x" in (rep.response_preview or "")
    assert client.usage.device_api_calls == 2
    assert client.usage.structured_failures == 1
    assert client.usage.decompose_fallbacks == 1
    assert client.usage.structured_events[-1]["failure_reason"].startswith("schema_error:unknown_agent_ids")


def test_I_mock_mode_deterministic_behavior_preserved():
    """I. Explicit use_mock=True preserves deterministic mock decompose & form_coalitions."""
    client = DeviceLLMClient(node_id="uav", config={"use_mock": True, "cache_responses": False})
    assign = client.decompose("Deliver", AGENTS, SUBTASKS)
    coals = client.form_coalitions(SUBTASKS, AGENTS)
    assert set(assign.keys()) == {"T_0", "T_1"}
    assert len(coals) >= 1 and coals[0]["members"] == ["uav_0", "vehicle_3"]
    assert client.usage.mock_responses == 2
    assert client.usage.fallback_responses == 0


def test_J_coalition_formation_strict_validation_and_retry():
    """J. Coalition formation enforces schema, rejects unknown IDs & bare non-coalition dicts, retries cleanly."""
    client = _make_real_device_client(max_fallback_rate=0.0, max_retries=2)
    bad_schema = '{"teams": [{"id": 0, "members": ["uav_0"]}]}'  # missing 'coalitions'
    bad_agent = json.dumps({"coalitions": [{"coalition_id": 0, "members": ["uav_0", "fake_agent"]}]})
    good = json.dumps({"coalitions": [{"coalition_id": 0, "members": ["uav_0", "vehicle_3"]}]})

    with patch.object(
        client,
        "_vllm_call",
        side_effect=[
            (bad_schema, 70, 20, 90, True),
            (bad_agent, 80, 20, 100, True),
            (good, 90, 20, 110, True),
        ],
    ):
        coals = client.form_coalitions(SUBTASKS, AGENTS)

    assert coals == [{"coalition_id": 0, "members": ["uav_0", "vehicle_3"]}]
    assert client.usage.form_coalitions_requests == 1
    assert client.usage.form_coalitions_fallbacks == 0
    assert client.usage.structured_provider_successes == 1
    assert client.usage.structured_retries == 2

    # Exhausting retries on form_coalitions fails strictly with domain & operation attribution
    strict_client = _make_real_device_client(max_fallback_rate=0.0, max_retries=1)
    with patch.object(strict_client, "_vllm_call", return_value=("not json", 40, 10, 50, True)), \
         patch.object(strict_client, "_mock_coalitions_from_inputs") as mock_c_fb:
        with pytest.raises(ExperimentFailed) as exc_info:
            strict_client.form_coalitions(SUBTASKS, AGENTS)
    mock_c_fb.assert_not_called()
    assert exc_info.value.report.domain == "uav"
    assert exc_info.value.report.operation == "form_coalitions"
    assert exc_info.value.report.retry_count == 1


def test_vllm_json_mode_capability_fallback():
    """vLLM structured calls send response_format=json_object and downgrade cleanly on HTTP 400/422."""
    client = _make_real_device_client()
    sent_payloads: list[dict] = []

    def _fake_post(url: str, json: dict):
        sent_payloads.append(dict(json))
        resp = MagicMock()
        if "response_format" in json:
            resp.status_code = 400
            return resp
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"assignments": {"T_0": ["uav_0"]}}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
        }
        return resp

    fake_http = MagicMock()
    fake_http.__enter__.return_value = fake_http
    fake_http.__exit__.return_value = False
    fake_http.post.side_effect = _fake_post

    with patch.object(httpx, "Client", return_value=fake_http):
        out = client.decompose("Deliver", AGENTS, [{"id": "T_0", "skills": ["sense"], "target": [10, 10]}])

    assert out == {"T_0": ["uav_0"]}
    assert "response_format" in sent_payloads[0]
    assert sent_payloads[0]["max_tokens"] >= 512
    assert "response_format" not in sent_payloads[1]
    assert client._vllm_json_mode_supported is False


def test_K_and_L_bc_collection_rejects_contaminated_or_invalid_episodes(monkeypatch):
    """K & L. Clean BC accepts VALID runs; contaminated/fallback/invalid episodes cannot enter clean BC."""
    pytest.importorskip("torch")
    import numpy as np

    clean_traj = [
        {"obs": np.zeros(17, dtype=np.float32), "rule_action": 0, "in_ppo_zone": True, "reward": 1.0}
    ]
    contaminated_res = {
        "metrics": {"scenario": "logistics", "seed": 1001, "success_rate": 100.0},
        "trajectory": clean_traj,
        "diagnostics": {},
        "llm_verification": {
            "status": "REAL_WITH_PARSE_FALLBACKS",
            "is_valid": False,
            "is_accepted": True,
            "contaminated_by_fallbacks": True,
            "cloud_real_calls": 1,
            "device_real_calls": 4,
            "mock_responses": 0,
            "fallback_responses": 1,
            "provider_failures": 0,
            "cache_hits": 0,
            "structured_requests": 2,
            "structured_provider_successes": 1,
        },
    }

    with patch.object(bc_mod, "run_tasks", return_value=[contaminated_res]):
        with pytest.raises(RuntimeError, match="Contaminated real-LLM episode"):
            bc_mod.collect_bc_dataset(
                seeds=[1001],
                scenarios=("logistics",),
                workers=1,
                max_steps=5,
                real_llm=True,
                real_llm_config={"max_fallback_rate": 0.0},
            )

    clean_res = {
        "metrics": {"scenario": "logistics", "seed": 1001, "success_rate": 100.0},
        "trajectory": clean_traj,
        "diagnostics": {},
        "llm_verification": {
            "status": "VALID",
            "is_valid": True,
            "is_accepted": True,
            "contaminated_by_fallbacks": False,
            "cloud_real_calls": 1,
            "device_real_calls": 4,
            "mock_responses": 0,
            "fallback_responses": 0,
            "heuristic_fallback_outputs": 0,
            "provider_failures": 0,
            "cache_hits": 0,
            "structured_requests": 2,
            "structured_provider_successes": 2,
        },
    }
    with patch.object(bc_mod, "run_tasks", return_value=[clean_res]):
        ds = bc_mod.collect_bc_dataset(
            seeds=[1001],
            scenarios=("logistics",),
            workers=1,
            max_steps=5,
            real_llm=True,
            real_llm_config={"max_fallback_rate": 0.0},
        )
    assert len(ds["obs"]) == 1
    assert ds["llm_summary"]["mock_responses"] == 0
    assert ds["llm_summary"]["cache_hits"] == 0
    assert ds["llm_summary"]["heuristic_fallback_outputs"] == 0
    assert ds["llm_summary"]["clean_episodes"] == 1
