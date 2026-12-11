"""Decentralized Hybrid architecture with domain-level multi-Device-LLM planning."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.coalition.formation import CoalitionFormation
from src.communication.models import (
    SharedPlan,
    discover_agent_type_domains,
    dominant_domain_for_coalition,
    domains_in_coalition,
)
from src.communication.peer_manager import PeerCommunicationManager
from src.control.q_learning import QLearningCA
from src.decomposition.distance_feasible_decomp import DistanceFeasibleDecomposer
from src.env.agents import AgentFleet, distance_matrix, dist
from src.env.daca_env import DACAEnv
from src.coordination.id_sanitizer import sanitize_assignments, sanitize_coalitions
from src.llm.cloud_llm_client import CloudLLMClient
from src.llm.device_llm_client import DeviceLLMClient


@dataclass
class DecentralizedHybridCoordinator:
    cloud_llm: CloudLLMClient
    device_llms: dict[str, DeviceLLMClient] = field(default_factory=dict)
    peer_manager: PeerCommunicationManager | None = None
    decomposer: DistanceFeasibleDecomposer | None = None
    coalition_formation: CoalitionFormation | None = None
    q_learning: QLearningCA = field(default_factory=QLearningCA)
    use_distance_decomp: bool = False
    use_coalition_feasibility: bool = False
    shared_plans: dict[int, SharedPlan] = field(default_factory=dict)
    local_reallocation_count: int = 0
    #Optimization 3: per-coalition context cache used to skip redundant
    #LLM planning cycles when a coalition's members/subtask/positions are
    #effectively unchanged since it was last actually planned.
    _coalition_plan_context: dict[int, dict[str, Any]] = field(default_factory=dict)
    position_delta_threshold: float = 5.0  # reuses C2 collision-avoidance scale
    continuity_engine: Any | None = None
    plan_repairer: Any | None = None
    experience_store: Any | None = None
    run_config: Any | None = None

    @property
    def device_llm(self) -> DeviceLLMClient:
        """Backward-compatible accessor — returns first registered Device LLM."""
        if not self.device_llms:
            return DeviceLLMClient(node_id="device_0")
        return next(iter(self.device_llms.values()))

    def _local_observation(self, env: DACAEnv, agent_id: str) -> dict[str, Any]:
        obs = env.get_observation()
        agent = env.fleet.get_agent(agent_id)
        return {
            "agent_id": agent_id,
            "agent_type": agent.agent_type.value,
            "position": [agent.position.x, agent.position.y, agent.position.z],
            "skills": agent.skills,
            "coalition_id": agent.coalition_id,
            "timestep": obs["timestep"],
            "subtasks": [
                         {
                            "subtask_id": s["id"],
                            "completed": s["completed"],
                           
                         }
                         for s in obs["subtasks"]
                        ]
        }

    def _fleet_observations(self, env: DACAEnv) -> dict[str, dict[str, Any]]:
        return {
            agent.agent_id: self._local_observation(env, agent.agent_id)
            for agent in env.fleet.agents
        }

    def _is_domain_mode(self, fleet: AgentFleet) -> bool:
        """True when device_llms are keyed by agent-type domain."""
        domains = discover_agent_type_domains(fleet)
        return any(domain in self.device_llms for domain in domains)

    def _domain_client(
        self, domain: str, fleet: AgentFleet
    ) -> DeviceLLMClient | None:
        """Resolve Device LLM client for a domain (domain-keyed or legacy per-agent)."""
        client = self.device_llms.get(domain)
        if client is not None:
            return client
        for agent_id in discover_agent_type_domains(fleet).get(domain, []):
            legacy = self.device_llms.get(agent_id)
            if legacy is not None:
                return legacy
        return None

    def _select_leader_domain(self, members: list[str], fleet: AgentFleet) -> str:
        return dominant_domain_for_coalition(members, fleet)
    
    def _coalition_assigned_subtasks(
        self, members: list[str], assignments_map: dict[str, list[str]]
    ) -> frozenset[str]:
        member_set = set(members)
        return frozenset(
            sid
            for sid, agents in assignments_map.items()
            if any(a in member_set for a in agents)
        )
    
    def _snapshot_coalition_context(
        self,
        coalition_id: int,
        members: list[str],
        env: DACAEnv,
        assignments_map: dict[str, list[str]],
    ) -> None:
        positions = {
            aid: (
                env.fleet.get_agent(aid).position.x,
                env.fleet.get_agent(aid).position.y,
            )
            for aid in members
            if env.fleet.has_agent(aid)
        }
    
        self._coalition_plan_context[coalition_id] = {
            "members": frozenset(members),
            "subtasks": self._coalition_assigned_subtasks(members, assignments_map),
            "positions": positions,
        }
    
    def _coalition_context_changed(
        self,
        coalition_id: int,
        members: list[str],
        env: DACAEnv,
        assignments_map: dict[str, list[str]],
    ) -> bool:
    
        if self.continuity_engine is None:
            return True

        cached = self._coalition_plan_context.get(coalition_id)
    
        if cached is None:
            return True
    
        if cached["members"] != frozenset(members):
            return True
    
        if cached["subtasks"] != self._coalition_assigned_subtasks(members, assignments_map):
            return True
    
        for aid in members:
            agent = env.fleet.get_agent(aid)
    
            if agent is None:
                return True
    
            old_pos = cached["positions"].get(aid)
    
            if old_pos is None:
                return True

            dx = agent.position.x - old_pos[0]
            dy = agent.position.y - old_pos[1]
    
            if (dx * dx + dy * dy) ** 0.5 > self.position_delta_threshold:
                return True
    
        return False

    def _update_domain_states(
        self,
        env: DACAEnv,
        members: list[str],
        domains: list[str],
        shared_plan_version: int,
    ) -> None:
        domain_map = discover_agent_type_domains(env.fleet)
        for domain in domains:
            client = self._domain_client(domain, env.fleet)
            if client is None:
                continue
            coalition_agents = [
                aid for aid in domain_map.get(domain, []) if aid in members
            ]
            obs_map = {
                aid: self._local_observation(env, aid) for aid in coalition_agents
            }
            client.update_local_state(
                local_observations=obs_map,
                shared_plan_version=shared_plan_version,
            )

    def _run_distributed_coalition_planning(
        self,
        coalition: dict[str, Any],
        env: DACAEnv,
        assignments_map: dict[str, list[str]],
    ) -> SharedPlan:
        """Leader domain plans → shares → peer domains review → merge → consensus."""
        pm = self.peer_manager
        if pm is None:
            cid = int(coalition.get("coalition_id", 0))
            return self.shared_plans.get(cid, SharedPlan(coalition_id=cid))

        members: list[str] = coalition.get("members", [])
        if not members:
            return SharedPlan(coalition_id=int(coalition.get("coalition_id", 0)))

        coalition_id = int(coalition.get("coalition_id", 0))
        leader_domain = self._select_leader_domain(members, env.fleet)
        domains = domains_in_coalition(members, env.fleet)
        shared = self.shared_plans.get(
            coalition_id,
            SharedPlan(
                coalition_id=coalition_id,
                leader=leader_domain,
                leader_domain=leader_domain,
            ),
        )

        # Optimization 8: Reduce Consensus Overhead when network is stable
        from src.config import get_thresholds
        c_opts = get_thresholds().get("optimizations", {}).get("consensus", {})
        if self.run_config is not None:
            skip_enabled = bool(getattr(self.run_config, "use_optimizations", True) and getattr(self.run_config, "consensus_skip", True))
        else:
            skip_enabled = bool(c_opts.get("skip_when_stable", True))

        if skip_enabled:
            domain_cqi = (
                float(np.mean(pm.domain_cqi_matrix))
                if pm.domain_cqi_matrix is not None
                else 1.0
            )
            stable_th = float(c_opts.get("stable_cqi_threshold", 0.65))
            if domain_cqi >= stable_th and shared.agent_assignments:
                pm.record_consensus_skipped()
                print(f"[CONSENSUS-SKIP] Step={env.state.timestep} CQI={domain_cqi:.3f} >= {stable_th:.2f} (skipping consensus round)")
                return shared

        t0 = time.perf_counter()
        pm.record_distributed_replanning()

        leader_client = self._domain_client(leader_domain, env.fleet)
        if leader_client is None:
            return shared

        coalition_subtasks = [
            sid
            for sid, agents in assignments_map.items()
            if any(a in members for a in agents)
        ]
        if not coalition_subtasks:
            return shared

        participant_domains = domains_in_coalition(members, env.fleet)
        capability_provider_domains: set[str] = set()
        subtask_map = {s.subtask_id: s for s in env.subtask_list}
        for sid in coalition_subtasks:
            st = subtask_map.get(sid)
            if st:
                for agent in env.fleet.agents:
                    if any(sk in st.required_skills for sk in agent.skills):
                        capability_provider_domains.add(agent.agent_type.value)

        all_registered_domains = list(self.device_llms.keys()) if self.device_llms else list(discover_agent_type_domains(env.fleet).keys())
        target_domains = set(participant_domains).union(capability_provider_domains).union(all_registered_domains)
        peer_domains = [
            d for d in sorted(target_domains)
            if d != leader_domain and self._domain_client(d, env.fleet) is not None
        ]

        coalition_state = {
            "coalition_id": coalition_id,
            "members": members,
            "subtasks": coalition_subtasks,
            "leader_domain": leader_domain,
            "domains": domains,
            "peer_domains": peer_domains,
        }

        all_coalition_domains = list(set(domains).union(peer_domains))
        self._update_domain_states(env, members, all_coalition_domains, shared.version)

        drained = pm.receive_messages(leader_domain)
        leader_msgs = [
            m for m in drained
            if m.payload.get("coalition_id") in (None, coalition_id)
        ]
        stray = [m for m in drained if m not in leader_msgs]
        if stray:
            pm.inboxes.setdefault(leader_domain, []).extend(stray)
        leader_client.ingest_messages(leader_msgs)

        leader_plan = leader_client.plan_local(
            coalition_id, members, shared, leader_msgs, coalition_state
        )

        pm.broadcast(
            leader_domain,
            "plan_proposal",
            {
                "coalition_id": coalition_id,
                "plan": leader_plan,
                "version": shared.version,
                "leader_domain": leader_domain,
            },
        )

        peer_reviews: list[dict[str, Any]] = []
        all_approved = True
        for peer_domain in peer_domains:
            peer_client = self._domain_client(peer_domain, env.fleet)
            if peer_client is None:
                continue
            drained_peer = pm.receive_messages(peer_domain)
            msgs = [
                m for m in drained_peer
                if m.payload.get("coalition_id") in (None, coalition_id)
            ]
            stray_peer = [m for m in drained_peer if m not in msgs]
            if stray_peer:
                pm.inboxes.setdefault(peer_domain, []).extend(stray_peer)
            peer_client.ingest_messages(msgs)
            for msg in msgs:
                if msg.message_type == "plan_proposal":
                    review = peer_client.review_peer_plan(
                        leader_domain, msg.payload.get("plan", {}), shared.version
                    )
                    peer_reviews.append({"peer_domain": peer_domain, "review": review})
                    if not review.get("approved", True) or review.get("revision"):
                        all_approved = False
                    pm.send_message(
                        peer_domain,
                        leader_domain,
                        "plan_review",
                        {"coalition_id": coalition_id, "review": review},
                    )

        # Event-Driven Consensus: if all peers approved without conflict, finalize directly!
        if all_approved or not peer_domains:
            merged_assignments = leader_plan.get("assignments", {})
        else:
            leader_reviews = pm.receive_messages(leader_domain)
            leader_client.ingest_messages(leader_reviews)
            merged = leader_client.merge_peer_plan(
                coalition_id, leader_plan, peer_reviews, shared.version
            )
            pm.record_plan_merge()
            merged_assignments = merged.get("merged_plan", {}).get(
                "assignments", leader_plan.get("assignments", {})
            )

        shared.leader = leader_domain
        shared.leader_domain = leader_domain
        shared.subtasks = coalition_subtasks
        shared.agent_assignments = {
            k: v for k, v in merged_assignments.items() if k in members
        }
        shared.bump_version("consensus")
        self.shared_plans[coalition_id] = shared

        if peer_domains:
            pm.multicast(
                leader_domain,
                peer_domains,
                "plan_final",
                {"coalition_id": coalition_id, "shared_plan": shared.to_dict()},
            )

        for domain in all_coalition_domains:
            client = self._domain_client(domain, env.fleet)
            if client:
                client.node_state.shared_plan_version = shared.version
                client.node_state.shared_plan = shared.to_dict()
                client.node_state.received_messages.clear()
                
        pm.record_consensus_round(time.perf_counter() - t0)
        return shared

    def _closer_domain_mate(
        self,
        agent_id: str,
        target: Any,
        fleet: AgentFleet,
        domain: str,
        current_dist: float,
        occupied_agents: set[str] | None = None,
        r_reach: float = 100.0,
    ) -> str | None:
        domain_map = discover_agent_type_domains(fleet)
        best_id, best_dist = None, current_dist
        if occupied_agents is None:
            occupied_agents = set()
        for aid in domain_map.get(domain, []):
            if aid == agent_id or aid in occupied_agents:
                continue
            agent = fleet.get_agent(aid)
            if agent is None:
                continue
            d = dist(agent.position, target)
            if d <= r_reach and d < best_dist * 0.8:
                best_id, best_dist = aid, d
        return best_id

    def _local_reassign(
        self,
        env: DACAEnv,
        assignments_map: dict[str, list[str]],
        coalitions: list[dict[str, Any]],
        cqi_matrix: np.ndarray,
    ) -> None:
        from src.decomposition.distance_feasible_decomp import validate_joint_assignment, validate_assignment_skills

        fleet = env.fleet
        live_agent_ids = {a.agent_id for a in fleet.agents}
        targets = {s.subtask_id: s.target for s in env.subtask_list}
        subtask_map = {s.subtask_id: s for s in env.subtask_list}
        domain_map = discover_agent_type_domains(fleet)
        agent_domain = {aid: d for d, ids in domain_map.items() for aid in ids}
        coalition_members_by_id = {
            c.get("coalition_id"): set(c.get("members", [])) for c in coalitions
        }
        sys_cqi_poor = (
            self.peer_manager is not None
            and self.peer_manager.domain_cqi_matrix is not None
            and float(np.mean(self.peer_manager.domain_cqi_matrix)) < 0.5
        )

        c_task = 30.0
        r_reach = 100.0
        if self.decomposer is not None:
            c_task = getattr(self.decomposer, "c_task", 30.0)
            r_reach = getattr(self.decomposer, "r_reach", 100.0)

        for sid, agent_list in list(assignments_map.items()):
            if not agent_list:
                continue
            st = subtask_map.get(sid)
            if st is None or st.completed:
                continue
            current_agent = agent_list[0]
            target = targets.get(sid)
            if target is None:
                continue
            domain = agent_domain.get(current_agent)
            if domain is None:
                continue

            # Agents currently occupied by other uncompleted subtasks
            occupied_by_others = {
                aid
                for other_sid, aids in assignments_map.items()
                if other_sid != sid and other_sid in subtask_map and not subtask_map[other_sid].completed
                for aid in aids
            }

            reason = None
            new_agent = None

            if current_agent not in live_agent_ids:
                reason = "agent_unavailable"
            else:
                is_curr_feasible = validate_joint_assignment(agent_list, st, fleet, c_task=c_task, r_reach=r_reach)
                current_dist = dist(fleet.get_agent(current_agent).position, target)
                
                # Check for closer unoccupied domain mate
                closer = self._closer_domain_mate(
                    current_agent, target, fleet, domain, current_dist,
                    occupied_agents=occupied_by_others, r_reach=r_reach
                )
                if closer is not None:
                    cand_team = [closer if a == current_agent else a for a in agent_list]
                    if validate_joint_assignment(cand_team, st, fleet, c_task=c_task, r_reach=r_reach):
                        reason = "closer_neighbor"
                        new_agent = closer
                elif not is_curr_feasible:
                    reason = "assignment_infeasible"
                elif sys_cqi_poor:
                    reason = "poor_cloud_comm"

            cid = next(
                (c for c, members in coalition_members_by_id.items() if current_agent in members),
                None,
            )
            if cid is not None and (coalition_members_by_id.get(cid, set()) - live_agent_ids):
                reason = reason or "coalition_broken"

            if reason and reason != "poor_cloud_comm" and new_agent is None:
                candidates = [
                    a for a in domain_map.get(domain, [])
                    if a in live_agent_ids and a not in occupied_by_others
                ]
                if not candidates:
                    continue

                # Filter to skill and distance feasible candidates
                feasible_candidates = [
                    a for a in candidates
                    if validate_joint_assignment([a if x == current_agent else x for x in agent_list], st, fleet, c_task=c_task, r_reach=r_reach)
                ]
                if feasible_candidates:
                    new_agent = min(
                        feasible_candidates,
                        key=lambda aid: dist(fleet.get_agent(aid).position, target),
                    )

            if new_agent is not None and new_agent != current_agent:
                cand_team = [new_agent if a == current_agent else a for a in agent_list]
                assignments_map[sid] = cand_team
                self.local_reallocation_count += 1
                print(f"[LOCAL-REALLOC] {sid}: {current_agent} -> {new_agent} ({reason})")

    def _try_experience_reuse(
        self,
        env: DACAEnv,
        fleet: AgentFleet,
        subtasks: list[Subtask],
    ) -> dict[str, list[str]]:
        if self.experience_store is None or not self.experience_store.enabled:
            return {}

        from src.memory.experience_store import compute_signature
        from src.decomposition.distance_feasible_decomp import validate_joint_assignment
        from src.env.agents import dist

        reused: dict[str, list[str]] = {}
        c_task = 30.0
        r_reach = 100.0
        if self.decomposer is not None:
            c_task = getattr(self.decomposer, "c_task", 30.0)
            r_reach = getattr(self.decomposer, "r_reach", 100.0)

        scenario = getattr(env, "scenario_name", "logistics")
        agent_types = [a.agent_type.value for a in fleet.agents]

        reused_agents: set[str] = set()
        for st in subtasks:
            if st.completed:
                continue
            if not fleet.agents:
                continue
            closest = min(fleet.agents, key=lambda a: dist(a.position, st.target))
            d_lead = dist(closest.position, st.target)
            sig = compute_signature(scenario, st.required_skills, agent_types, d_lead)

            self.experience_store.reuse_attempts += 1
            stored_plan = self.experience_store.lookup(sig)
            if stored_plan:
                candidate_agents = stored_plan.get(st.subtask_id, [])
                if isinstance(candidate_agents, str):
                    candidate_agents = [candidate_agents]
                valid_ids = {a.agent_id for a in fleet.agents}
                if (
                    candidate_agents
                    and all(aid in valid_ids for aid in candidate_agents)
                    and not any(aid in reused_agents for aid in candidate_agents)
                    and validate_joint_assignment(candidate_agents, st, fleet, c_task, r_reach)
                ):
                    reused[st.subtask_id] = candidate_agents
                    reused_agents.update(candidate_agents)
                    self.experience_store.reuse_hits += 1
                    print(f"[EXPERIENCE-REUSE] Reused plan for subtask {st.subtask_id}: {candidate_agents}")

        return reused

    def plan(
        self,
        env: DACAEnv,
        cqi_matrix: np.ndarray | None = None,
    ) -> tuple[dict, list[dict], bool]:
        fleet = env.fleet
        subtasks = env.subtask_list

        # Plan Continuity Check: If active plan remains valid, continue execution!
        if self.continuity_engine is not None and self.continuity_engine.active_context is not None:
            if self.continuity_engine.can_continue_plan(fleet, subtasks, cqi_matrix):
                print("[PLAN-CONTINUITY] Decentralized reusing valid active plan with updated assignments (0 LLM calls)")
                assignments = self.continuity_engine.get_updated_executable_assignments(fleet, subtasks)
                coalitions = self.continuity_engine.active_context.coalitions
                return assignments, coalitions, False


        obs = env.get_observation()
        dist_mat = distance_matrix(fleet.agents)
        if cqi_matrix is None:
            cqi_matrix = np.ones(dist_mat.shape)

        if self.peer_manager:
            agent_ids = [a.agent_id for a in fleet.agents]
            domain_map = discover_agent_type_domains(fleet)
            if self._is_domain_mode(fleet):
                self.peer_manager.set_domain_topology(
                    domain_map, agent_ids, cqi_matrix
                )
            else:
                self.peer_manager.set_topology(agent_ids, cqi_matrix)

        reused_assignments = self._try_experience_reuse(env, fleet, subtasks)
        pending_subtasks = [s for s in subtasks if not s.completed and s.subtask_id not in reused_assignments]

        if reused_assignments and not pending_subtasks:
            print("[EXPERIENCE-REUSE] Decentralized reusing validated experience store assignments for all subtasks (0 LLM decomp calls)")
            assignments_map = reused_assignments
        else:
            if self.use_distance_decomp and self.decomposer:
                assignments_map = self.decomposer.decompose(
                    obs["instruction"], fleet, subtasks
                )
            else:
                raw_assignments = self.device_llm.decompose(
                    obs["instruction"], obs["agents"], obs["subtasks"]
                )
                assignments_map = sanitize_assignments(raw_assignments, fleet, subtasks)
            if reused_assignments:
                assignments_map.update(reused_assignments)

        if self.use_coalition_feasibility and self.coalition_formation:
            coalitions = self.coalition_formation.form(
                fleet, subtasks, dist_mat, cqi_matrix
            )
        else:
            raw_coalitions = self.device_llm.form_coalitions(
                obs["subtasks"], obs["agents"]
            )
            coalitions = sanitize_coalitions(raw_coalitions, fleet)

        self._local_reassign(env, assignments_map, coalitions, cqi_matrix)

        if self.device_llms and self.peer_manager:
            for coalition in coalitions:
                coalition_id = int(coalition.get("coalition_id", 0))
                members = coalition.get("members", [])
                coalition_subtasks = [
                    sid
                    for sid, agents in assignments_map.items()
                    if any(a in members for a in agents)
                ]
                if not coalition_subtasks:
                    continue
                if not self._coalition_context_changed(
                    coalition_id, members, env, assignments_map
                ):
                    self.plan_reuse_count += 1
                    continue
                self._run_distributed_coalition_planning(
                    coalition, env, assignments_map
                )
                self._snapshot_coalition_context(
                    coalition_id, members, env, assignments_map
                )
        else:
            self.device_llm.coordinate_locally(
                coalitions, self._fleet_observations(env)
            )

        if self.continuity_engine is not None:
            self.continuity_engine.set_active_plan(assignments_map, coalitions, subtasks, mode=1)

        return assignments_map, coalitions, True

    def execute_step(
        self,
        env: DACAEnv,
        assignments: dict[str, list[str]],
    ) -> None:
        self.q_learning.activate()
        targets = {s.subtask_id: s.target for s in env.subtask_list}
        agent_assignments = {}
        for sid, agents in list(assignments.items()):
            for aid in agents:
                agent_assignments[aid] = sid
        self.q_learning.step(env.fleet, agent_assignments, targets)

        for sid, agent_list in list(assignments.items()):
            if not agent_list:
                continue
            subtask = next((s for s in env.subtask_list if s.subtask_id == sid), None)
            if subtask:
                from src.coordination.constants import get_completion_radius
                from src.decomposition.distance_feasible_decomp import validate_task_completion
                radius = get_completion_radius(getattr(env, "thresholds", None), getattr(env, "scenario_name", None))
                if validate_task_completion(agent_list, subtask, env.fleet, radius):
                    env.mark_subtask_complete(sid)
                    if self.continuity_engine is not None:
                        self.continuity_engine.mark_subtask_completed(sid)
                    assignments.pop(sid, None)
