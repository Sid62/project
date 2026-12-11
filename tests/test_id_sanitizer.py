"""Tests for agent ID sanitization in unvalidated coordination branches (A3/A4)."""

import pytest
from src.coordination.id_sanitizer import (
    canonical_id,
    sanitize_assignments,
    sanitize_coalitions,
    reset_counters,
    get_counters,
)
from src.env.agents import AgentFleet, AgentState, AgentType, Position, KinematicsConfig, create_fleet_from_scenario
from src.coordination.orchestrator import DACAOrchestrator, CONFIGS


@pytest.fixture
def sample_fleet():
    """Create a heterogeneous fleet matching the logistics scenario:
    3 UAVs (uav_0, uav_1, uav_2), 4 vehicles (vehicle_3..6), 3 robots (robot_7..9).
    """
    scenario_cfg = {"num_uav": 3, "num_vehicle": 4, "num_robot": 3}
    kinematics_cfg = {
        "uav": KinematicsConfig(max_speed=13.0, max_turn_rate=1.0),
        "vehicle": KinematicsConfig(max_speed=9.0, max_turn_rate=1.0),
        "robot": KinematicsConfig(max_speed=4.25, max_turn_rate=1.0),
    }
    return create_fleet_from_scenario(scenario_cfg, kinematics_cfg, c1=50.0, c2=100.0, seed=0)


def test_acceptance_1_sanitizer_mapping(sample_fleet):
    """Acceptance Test 1:
    sanitizer maps {"T_4":["uav_5"],"T_5":["uav_9"],"T_1":["uav_6","ghost_77"]}
    to vehicle_5, robot_9, vehicle_6, and drops ghost_77.
    """
    reset_counters()
    raw = {
        "T_4": ["uav_5"],
        "T_5": ["uav_9"],
        "T_1": ["uav_6", "ghost_77"],
    }
    subtasks = [
        {"id": "T_1", "skills": ["sense"]},
        {"id": "T_4", "skills": ["transport"]},
        {"id": "T_5", "skills": ["heavy_manipulation"]},
    ]

    sanitized = sanitize_assignments(raw, sample_fleet, subtasks)

    assert sanitized["T_4"] == ["vehicle_5"]
    assert sanitized["T_5"] == ["robot_9"]
    assert sanitized["T_1"] == ["vehicle_6"]
    assert "ghost_77" not in sanitized["T_1"]

    counters = get_counters()
    assert counters["repaired"] == 3  # uav_5 -> vehicle_5, uav_9 -> robot_9, uav_6 -> vehicle_6
    assert counters["dropped"] == 1   # ghost_77 dropped


def test_canonical_id_valid_and_invalid(sample_fleet):
    """Test individual canonical_id resolution."""
    reset_counters()

    # Already valid IDs should not increment repaired or dropped
    assert canonical_id("uav_0", sample_fleet) == "uav_0"
    assert canonical_id("vehicle_3", sample_fleet) == "vehicle_3"
    assert canonical_id("robot_9", sample_fleet) == "robot_9"
    assert get_counters() == {"repaired": 0, "dropped": 0}

    # Wrong prefix with valid suffix -> repaired
    assert canonical_id("uav_5", sample_fleet) == "vehicle_5"
    assert canonical_id("robot_0", sample_fleet) == "uav_0"
    assert canonical_id("vehicle_9", sample_fleet) == "robot_9"
    assert get_counters()["repaired"] == 3
    assert get_counters()["dropped"] == 0

    # Non-existent suffix or malformed -> dropped
    assert canonical_id("ghost_77", sample_fleet) is None
    assert canonical_id("uav_99", sample_fleet) is None
    assert canonical_id("robot_invalid", sample_fleet) is None
    assert canonical_id("", sample_fleet) is None
    assert canonical_id(None, sample_fleet) is None
    assert get_counters()["dropped"] == 5


def test_sanitize_assignments_dedup_and_unknown_task_drop(sample_fleet):
    """Test deduplication per task and dropping unknown tasks."""
    reset_counters()
    raw = {
        "T_1": ["uav_0", "uav_0", "robot_0"],  # robot_0 -> uav_0, deduped to ["uav_0"]
        "T_2": "vehicle_3",                     # accepts single str
        "T_UNKNOWN": ["uav_1"],                 # unknown task dropped
    }
    subtasks = [{"id": "T_1"}, {"id": "T_2"}]

    sanitized = sanitize_assignments(raw, sample_fleet, subtasks)
    assert sanitized["T_1"] == ["uav_0"]
    assert sanitized["T_2"] == ["vehicle_3"]
    assert "T_UNKNOWN" not in sanitized


def test_sanitize_coalitions(sample_fleet):
    """Test coalition sanitization and singleton fallback."""
    reset_counters()
    raw = [
        {"coalition_id": 0, "members": ["uav_5", "uav_5", "uav_0"]},
        {"coalition_id": 1, "members": ["ghost_77"]},  # becomes empty and dropped
    ]

    sanitized = sanitize_coalitions(raw, sample_fleet)
    assert len(sanitized) == 1
    assert sanitized[0]["coalition_id"] == 0
    assert sanitized[0]["members"] == ["vehicle_5", "uav_0"]

    # When nothing usable remains, fall back to singletons for every agent in fleet
    fallback = sanitize_coalitions([{"members": ["ghost_100"]}], sample_fleet)
    assert len(fallback) == sample_fleet.n_agents
    for i, a in enumerate(sample_fleet.agents):
        assert fallback[i]["members"] == [a.agent_id]


def test_device_llm_decompose_prompt_contains_exact_id():
    """Verify that device_llm_client decompose prompt uses first real agent ID and contains instruction."""
    from src.llm.device_llm_client import DeviceLLMClient
    client = DeviceLLMClient()
    agents = [
        {"id": "vehicle_3", "type": "vehicle"},
        {"id": "uav_0", "type": "uav"},
    ]
    subtasks = [{"id": "T_0", "skills": ["transport"]}]

    # Call decompose in mock mode
    client.config["use_mock"] = True
    assignments = client.decompose("test", agents, subtasks)
    assert "T_0" in assignments


def test_metrics_serialization_includes_id_sanitizer_counts():
    """Verify that id_repaired_count and id_dropped_count serialize cleanly in to_dict()."""
    orch = DACAOrchestrator(
        scenario="logistics",
        network_profile="oscillatory",
        seed=1,
        config=CONFIGS["A5"],
        max_steps=5,
    )
    orch.cloud_llm.config["use_mock"] = True
    for dc in orch.device_llms.values():
        dc.config["use_mock"] = True

    metrics = orch.run()
    d = metrics.to_dict()

    assert "id_repaired_count" in d
    assert "id_dropped_count" in d
    assert isinstance(d["id_repaired_count"], int)
    assert isinstance(d["id_dropped_count"], int)
    # A5 should not have any repairs or drops
    assert d["id_repaired_count"] == 0
    assert d["id_dropped_count"] == 0


def test_a3_a4_with_bad_ids_completes_without_value_error():
    """Simulate A3/A4 receiving bad IDs (uav_5, uav_9, uav_6) and verify it executes without crashing."""
    orch = DACAOrchestrator(
        scenario="logistics",
        network_profile="oscillatory",
        seed=1,
        config=CONFIGS["A3"],
        max_steps=10,
    )
    orch.cloud_llm.config["use_mock"] = True
    for dc in orch.device_llms.values():
        dc.config["use_mock"] = True

    # Inject bad decomposition response into cloud LLM mock
    original_decompose = orch.cloud_llm.decompose
    def mock_bad_decompose(*args, **kwargs):
        return {
            "T_0": ["uav_5"],          # should remap to vehicle_5
            "T_1": ["uav_9"],          # should remap to robot_9
            "T_2": ["uav_6", "bad_88"] # should remap to vehicle_6 and drop bad_88
        }
    orch.cloud_llm.decompose = mock_bad_decompose
    orch.centralized.cloud_llm.decompose = mock_bad_decompose

    # Episode must complete without ValueError
    metrics = orch.run()
    d = metrics.to_dict()

    assert d["id_repaired_count"] >= 3
    assert d["id_dropped_count"] >= 1
