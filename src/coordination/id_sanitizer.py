"""Deterministic agent and assignment ID sanitizer for unvalidated coordination paths.

Provides structural canonicalization of agent IDs:
- Valid IDs in the fleet roster are preserved.
- IDs with the wrong type prefix but a valid numeric suffix (e.g. 'uav_5' instead of
  'vehicle_5') are remapped to the unique fleet agent with that index.
- Unknown IDs or unparseable IDs are dropped.
- NO domain feasibility (skills, R_reach, C_task) checks are applied here.
"""

from __future__ import annotations

import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.env.agents import AgentFleet
    from src.env.subtasks import Subtask

# Module-level counters
repaired: int = 0
dropped: int = 0


def reset_counters() -> None:
    """Reset module-level repaired and dropped counters."""
    global repaired, dropped
    repaired = 0
    dropped = 0


def get_counters() -> dict[str, int]:
    """Retrieve current values of repaired and dropped counters."""
    return {"repaired": repaired, "dropped": dropped}


def canonical_id(raw_id: str, fleet: AgentFleet) -> str | None:
    """Canonicalize a single agent ID against the fleet roster.

    - If raw_id is in fleet roster, return it unchanged (no repair/drop logged).
    - Else if trailing numeric suffix matches the unique fleet agent with that index,
      remap to that agent, log [ID-REPAIR], increment repaired counter, and return it.
    - Else drop: log [ID-DROP], increment dropped counter, and return None.
    """
    global repaired, dropped

    if not isinstance(raw_id, str):
        dropped += 1
        print(f"[ID-DROP] Dropping invalid agent ID '{raw_id}'")
        return None

    stripped_id = raw_id.strip()
    if not stripped_id:
        dropped += 1
        print(f"[ID-DROP] Dropping invalid agent ID '{raw_id}'")
        return None

    # Check if already a valid fleet agent ID
    if fleet.has_agent(stripped_id):
        return stripped_id

    # Extract trailing numeric suffix
    match = re.search(r"(\d+)$", stripped_id)
    if not match:
        dropped += 1
        print(f"[ID-DROP] Dropping invalid agent ID '{raw_id}'")
        return None

    target_idx = int(match.group(1))

    # Fleet IDs are '<type>_<global_index>' where global_index is unique fleet-wide.
    # Match against fleet agents by trailing numeric suffix.
    matched_agent_id: str | None = None
    if 0 <= target_idx < len(fleet.agents):
        cand = fleet.agents[target_idx].agent_id
        cand_m = re.search(r"(\d+)$", cand)
        if cand_m and int(cand_m.group(1)) == target_idx:
            matched_agent_id = cand

    if matched_agent_id is None:
        for a in fleet.agents:
            cand_m = re.search(r"(\d+)$", a.agent_id)
            if cand_m and int(cand_m.group(1)) == target_idx:
                matched_agent_id = a.agent_id
                break

    if matched_agent_id is not None:
        repaired += 1
        print(f"[ID-REPAIR] Remapped '{raw_id}' -> '{matched_agent_id}'")
        return matched_agent_id

    dropped += 1
    print(f"[ID-DROP] Dropping invalid agent ID '{raw_id}'")
    return None


def sanitize_assignments(
    raw: Any,
    fleet: AgentFleet,
    subtasks: list[Subtask] | list[dict] | None = None,
) -> dict[str, list[str]]:
    """Sanitize task assignments dictionary.

    - Accept str or list of agent IDs per task.
    - De-dup agent IDs per task preserving order.
    - Drop unknown task IDs if subtasks is provided.
    - Re-map agent IDs using canonical_id() (drops invalid/unmatched IDs).
    - NO skill, reach, or capacity feasibility logic applied.
    """
    if not isinstance(raw, dict):
        return {}

    raw_assignments: dict[str, Any] = (
        raw["assignments"]
        if "assignments" in raw and isinstance(raw["assignments"], dict)
        else raw
    )

    valid_task_ids: set[str] | None = None
    if subtasks is not None:
        valid_task_ids = set()
        for st in subtasks:
            if hasattr(st, "subtask_id"):
                valid_task_ids.add(str(st.subtask_id))
            elif isinstance(st, dict):
                sid = st.get("id") or st.get("subtask_id")
                if sid is not None:
                    valid_task_ids.add(str(sid))

    sanitized: dict[str, list[str]] = {}
    for task_id, raw_agents in raw_assignments.items():
        tid = str(task_id)
        if valid_task_ids is not None and tid not in valid_task_ids:
            continue

        if isinstance(raw_agents, str):
            candidate_list = [raw_agents]
        elif isinstance(raw_agents, (list, tuple)):
            candidate_list = list(raw_agents)
        else:
            candidate_list = []

        cleaned_agents: list[str] = []
        seen: set[str] = set()
        for aid in candidate_list:
            cid = canonical_id(aid, fleet)
            if cid is not None and cid not in seen:
                seen.add(cid)
                cleaned_agents.append(cid)

        sanitized[tid] = cleaned_agents

    return sanitized


def sanitize_coalitions(raw: Any, fleet: AgentFleet) -> list[dict[str, Any]]:
    """Sanitize coalitions structure.

    - Remap member agent IDs using canonical_id().
    - De-dup member IDs within each coalition.
    - Drop empty coalitions.
    - If nothing usable remains, fall back to per-agent singletons.
    """
    if isinstance(raw, dict) and "coalitions" in raw:
        raw_coalitions = raw["coalitions"]
    elif isinstance(raw, list):
        raw_coalitions = raw
    else:
        raw_coalitions = []

    sanitized: list[dict[str, Any]] = []
    if isinstance(raw_coalitions, list):
        for i, c in enumerate(raw_coalitions):
            if not isinstance(c, dict):
                continue
            members = c.get("members", [])
            if isinstance(members, str):
                members = [members]
            elif not isinstance(members, (list, tuple)):
                members = []

            cleaned_members: list[str] = []
            seen: set[str] = set()
            for aid in members:
                cid = canonical_id(aid, fleet)
                if cid is not None and cid not in seen:
                    seen.add(cid)
                    cleaned_members.append(cid)

            if cleaned_members:
                cid_val = c.get("coalition_id", len(sanitized))
                sanitized.append({
                    "coalition_id": cid_val,
                    "members": cleaned_members,
                })

    if not sanitized:
        sanitized = [
            {"coalition_id": i, "members": [a.agent_id]}
            for i, a in enumerate(fleet.agents)
        ]

    return sanitized
