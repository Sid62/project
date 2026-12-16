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


def test_M_vllm_http_400_diagnostics_and_no_secret_leak(capsys):
    """Issue 2: Capture rich HTTP 400 diagnostics (status, body, served model, chars/tokens, max_tokens, op, domain, step)."""
    robot_client = DeviceLLMClient(
        node_id="robot",
        managed_agent_ids=["robot_7", "robot_8", "robot_9"],
        config={
            "use_mock": False,
            "cache_responses": False,
            "strict_real_llm": True,
            "max_fallback_rate": 0.0,
            "device": {
                "provider": "vllm",
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "base_url": "http://127.0.0.1:8000/v1",
                "max_tokens": 512,
                "structured_max_retries": 0,
                "temperature": 0.0,
            },
        },
    )
    robot_client.set_step(3)

    def _fake_post(url: str, json: dict):
        resp = MagicMock()
        resp.status_code = 400
        resp.text = (
            '{"error": {"message": "This model\'s maximum context length is 4096 tokens. '
            'However, you requested 4600 tokens (4088 in the messages, 512 in the completion). '
            'Bearer nvapi-SECRET-KEY-SHOULD-REDACT"}}'
        )
        req = httpx.Request("POST", url)
        resp.raise_for_status.side_effect = httpx.HTTPStatusError("400 Bad Request", request=req, response=resp)
        return resp

    def _fake_get(url: str):
        r = MagicMock()
        r.status_code = 200
        r.json.return_value = {"data": [{"id": "Qwen/Qwen2.5-3B-Instruct"}]}
        return r

    fake_http = MagicMock()
    fake_http.__enter__.return_value = fake_http
    fake_http.__exit__.return_value = False
    fake_http.post.side_effect = _fake_post
    fake_http.get.side_effect = _fake_get

    with patch.object(httpx, "Client", return_value=fake_http):
        with pytest.raises(ExperimentFailed) as exc_info:
            robot_client.reallocate_remaining(
                [{"id": "T_0", "skills": ["lift"], "target": [10.0, 20.0]}],
                [{"id": "robot_7", "type": "robot", "skills": ["lift"]}],
                [[0.0]],
                [[1.0]],
                scope_to_managed=False,
            )

    out = capsys.readouterr().out
    assert "[VLLM-HTTP-ERROR]" in out
    assert "nvapi-SECRET-KEY-SHOULD-REDACT" not in out
    rep = exc_info.value.report
    assert rep.domain == "robot"
    assert rep.operation == "reallocate_remaining"
    assert rep.simulation_step == 3
    assert rep.http_status == 400
    assert rep.http_error_details is not None
    d = rep.http_error_details
    assert d["http_status"] == 400
    assert d["served_model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert d["endpoint"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert d["prompt_chars"] > 0
    assert d["estimated_prompt_tokens"] > 0
    assert d["requested_max_tokens"] == 512
    assert d["operation"] == "reallocate_remaining"
    assert d["domain"] == "robot"
    assert d["simulation_step"] == 3
    assert "maximum context length" in d["response_body"]
    assert "nvapi-SECRET-KEY-SHOULD-REDACT" not in d["response_body"]
    # Context-overflow 400 must not falsely disable response_format support
    assert robot_client._vllm_json_mode_supported is True


def test_N_coalition_matrix_slicing_dimensions_and_mapping():
    """Issue 2: Coalition-specific matrix slicing shrinks NxN -> KxK with exact agent ordering & values."""
    import numpy as np
    from src.communication.peer_manager import PeerCommunicationManager
    from src.env.agents import AgentFleet, AgentState, AgentType, KinematicsConfig, Position
    from src.reallocation.post_switch import PostSwitchReallocator

    agents = []
    for i in range(10):
        atype = AgentType.UAV if i < 3 else (AgentType.VEHICLE if i < 6 else AgentType.ROBOT)
        prefix = "uav" if i < 3 else ("vehicle" if i < 6 else "robot")
        skills = ["navigate"] if i < 6 else ["lift", "rescue"]
        agents.append(AgentState(f"{prefix}_{i}", atype, Position(float(i * 5), float(i * 3)), skills=skills))

    kin = {"uav": KinematicsConfig(13, 1.5), "vehicle": KinematicsConfig(9, 0.8), "robot": KinematicsConfig(4.25, 2.0)}
    fleet = AgentFleet(agents, kin)
    full_dist = np.array(
        [[0.0 if i == j else float(abs(i - j) * 3.0 + 0.1 * i + 0.01 * j) for j in range(10)] for i in range(10)]
    )
    full_cqi = np.array([[round(1.0 - 0.05 * abs(i - j), 4) for j in range(10)] for i in range(10)])

    robot_client = DeviceLLMClient(
        node_id="robot",
        managed_agent_ids=["robot_6", "robot_7", "robot_8", "robot_9"],
        config={
            "use_mock": False,
            "cache_responses": False,
            "strict_real_llm": True,
            "max_fallback_rate": 0.0,
            "device": {"provider": "vllm", "model": "Qwen/Qwen2.5-3B-Instruct", "max_tokens": 512, "structured_max_retries": 0},
        },
    )
    uav_client = DeviceLLMClient(
        node_id="uav",
        managed_agent_ids=["uav_0", "uav_1", "uav_2"],
        config=dict(robot_client.config),
    )
    pm = PeerCommunicationManager()
    pm.register_domain_peers(["uav", "robot"])

    realloc = PostSwitchReallocator(device_llms={"uav": uav_client, "robot": robot_client}, peer_manager=pm)
    members = ["robot_8", "robot_6", "uav_1"]
    ordered_agents, order_ids, sliced_d, sliced_q = realloc.slice_coalition_inputs(
        members, fleet, full_dist, full_cqi
    )
    assert order_ids == ["robot_8", "robot_6", "uav_1"]
    assert [a["id"] for a in ordered_agents] == order_ids
    assert sliced_d.shape == (3, 3)
    assert sliced_q.shape == (3, 3)
    orig_idx = {"robot_8": 8, "robot_6": 6, "uav_1": 1}
    for r_i, a_i in enumerate(order_ids):
        for c_j, a_j in enumerate(order_ids):
            assert sliced_d[r_i, c_j] == full_dist[orig_idx[a_i], orig_idx[a_j]]
            assert sliced_q[r_i, c_j] == full_cqi[orig_idx[a_i], orig_idx[a_j]]

    prompts_seen: list[str] = []

    def _fake_vllm(prompt: str):
        prompts_seen.append(prompt)
        return (
            json.dumps({"coalitions": [{"coalition_id": 2, "members": ["robot_8", "robot_6"], "subtasks": ["T_0"]}]}),
            40,
            15,
            55,
            True,
        )

    with patch.object(robot_client, "_vllm_call", side_effect=_fake_vllm), \
         patch.object(uav_client, "_vllm_call", return_value=('{"approved": true}', 20, 5, 25, True)):
        res = realloc._distributed_realloc_coalition(
            {"coalition_id": 2, "members": members},
            [{"id": "T_0", "skills": ["lift"], "target": [30.0, 20.0]}],
            fleet,
            full_dist,
            full_cqi,
        )

    assert res["coalition_id"] == 2
    assert res["members"] == ["robot_8", "robot_6"]
    assert len(prompts_seen) == 1
    assert 'Agent ID order: ["robot_8", "robot_6", "uav_1"]' in prompts_seen[0]
    sent_d = robot_client._extract_labeled_json(prompts_seen[0], "Distance matrix D(t) (indexed by Agent ID order)")
    sent_q = robot_client._extract_labeled_json(prompts_seen[0], "CQI matrix Q(t) (indexed by Agent ID order)")
    assert len(sent_d) == 3 and all(len(row) == 3 for row in sent_d)
    assert len(sent_q) == 3 and all(len(row) == 3 for row in sent_q)
    assert sent_d == sliced_d.tolist()
    assert sent_q == sliced_q.tolist()


def test_O_to_Q_reallocate_remaining_strict_validation_retries_and_counters():
    """Issue 3: Tests 6, 7, 8, 9, 10 for reallocate_remaining strict schema, Gamma, retries & counters."""
    client = DeviceLLMClient(
        node_id="robot",
        managed_agent_ids=["robot_0", "robot_1"],
        config={
            "use_mock": False,
            "cache_responses": False,
            "strict_real_llm": True,
            "max_fallback_rate": 0.0,
            "device": {
                "provider": "vllm",
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "max_tokens": 512,
                "structured_max_retries": 2,
                "temperature": 0.0,
            },
        },
    )
    agents = [
        {"id": "robot_0", "type": "robot", "skills": ["lift"]},
        {"id": "robot_1", "type": "robot", "skills": ["rescue"]},
    ]
    remaining = [{"id": "T_2", "skills": ["lift"], "target": [10.0, 10.0]}]
    good_d = [[0.0, 10.0], [10.0, 0.0]]
    good_q = [[1.0, 0.85], [0.85, 1.0]]

    # 6. Valid reallocation JSON succeeds cleanly with accurate counters
    valid_payload = json.dumps({"coalitions": [{"coalition_id": 1, "members": ["robot_0", "robot_1"], "subtasks": ["T_2"]}]})
    with patch.object(client, "_vllm_call", return_value=(valid_payload, 50, 20, 70, True)):
        out = client.reallocate_remaining(
            remaining, agents, good_d, good_q, scope_to_managed=False, expected_coalition_ids=[1]
        )
    assert out == [{"coalition_id": 1, "members": ["robot_0", "robot_1"], "subtasks": ["T_2"]}]
    assert client.usage.reallocate_requests == 1
    assert client.usage.reallocate_fallbacks == 0
    assert client.usage.structured_requests == 1
    assert client.usage.structured_provider_successes == 1
    assert client.usage.operation_counts.get("reallocate_remaining") == 1

    # 7 & 8. Malformed JSON, unknown agent ID, unknown subtask ID, and Gamma violation all reject & trigger retry
    bad_q = [[1.0, 0.05], [0.05, 1.0]]  # pair Gamma = 0.05 < 0.3
    retry_client = DeviceLLMClient(node_id="robot", managed_agent_ids=["robot_0", "robot_1"], config=dict(client.config))
    retry_client.config["device"] = dict(client.config["device"], structured_max_retries=4)
    responses = [
        ('{"coalitions": [{"coalition_id": 1', 40, 10, 50, True),  # truncated JSON
        (json.dumps({"coalitions": [{"coalition_id": 1, "members": ["ghost_9"], "subtasks": ["T_2"]}]}), 50, 15, 65, True),  # unknown agent
        (json.dumps({"coalitions": [{"coalition_id": 1, "members": ["robot_0"], "subtasks": ["T_999"]}]}), 50, 15, 65, True),  # unknown subtask
        (json.dumps({"coalitions": [{"coalition_id": 1, "members": ["robot_0", "robot_1"], "subtasks": ["T_2"]}]}), 50, 15, 65, True),  # Gamma < 0.3
        (json.dumps({"coalitions": [{"coalition_id": 1, "members": ["robot_0"], "subtasks": ["T_2"]}]}), 50, 15, 65, True),  # valid singleton Gamma=1.0
    ]
    prompts_seen: list[str] = []

    def _retry_vllm(prompt: str):
        prompts_seen.append(prompt)
        return responses[len(prompts_seen) - 1]

    with patch.object(retry_client, "_vllm_call", side_effect=_retry_vllm):
        out2 = retry_client.reallocate_remaining(
            remaining, agents, good_d, bad_q, scope_to_managed=False, expected_coalition_ids=[1], gamma_min=0.3
        )
    assert out2 == [{"coalition_id": 1, "members": ["robot_0"], "subtasks": ["T_2"]}]
    assert len(prompts_seen) == 5
    assert "truncated_json" in prompts_seen[1]
    assert "unknown_agent_ids" in prompts_seen[2]
    assert "unknown_subtask_ids" in prompts_seen[3]
    assert "gamma_constraint_violated" in prompts_seen[4]
    assert retry_client.usage.structured_retries == 4
    assert retry_client.usage.reallocate_requests == 1
    assert retry_client.usage.reallocate_fallbacks == 0
    assert retry_client.usage.structured_provider_successes == 1

    # 9 & 10. Retry exhaustion with empty/malformed coalitions in strict real mode raises ExperimentFailed & tracks counters
    strict_fail_client = DeviceLLMClient(node_id="robot", managed_agent_ids=["robot_0", "robot_1"], config=dict(client.config))
    strict_fail_client.config["device"] = dict(client.config["device"], structured_max_retries=1)
    with patch.object(strict_fail_client, "_vllm_call", return_value=('{"coalitions": []}', 30, 10, 40, True)), \
         patch.object(strict_fail_client, "_mock_coalitions_from_inputs") as mock_fb:
        with pytest.raises(ExperimentFailed) as exc_info:
            strict_fail_client.reallocate_remaining(
                remaining, agents, good_d, good_q, scope_to_managed=False, expected_coalition_ids=[1]
            )
    mock_fb.assert_not_called()
    assert exc_info.value.report.operation == "reallocate_remaining"
    assert exc_info.value.report.domain == "robot"
    assert "empty_coalitions" in exc_info.value.report.failure_reason
    assert strict_fail_client.usage.reallocate_requests == 1
    assert strict_fail_client.usage.reallocate_fallbacks == 1
    assert strict_fail_client.usage.structured_failures == 1
    assert strict_fail_client.usage.operation_fallbacks.get("reallocate_remaining") == 1

    # Aggregate counters across domains match accurately
    from src.llm.device_llm_client import aggregate_device_usage

    agg = aggregate_device_usage({"c1": client, "c2": retry_client, "c3": strict_fail_client})
    assert agg.reallocate_requests == 3
    assert agg.reallocate_fallbacks == 1
    assert agg.structured_requests == 3
    assert agg.structured_provider_successes == 2
    assert agg.structured_retries == 5
    assert agg.structured_failures == 1
    assert agg.operation_counts.get("reallocate_remaining") == 8  # 1 + 5 + 2 calls
    assert agg.operation_fallbacks.get("reallocate_remaining") == 1


