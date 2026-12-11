#!/usr/bin/env python3
"""Golden baseline check for DACA-HMAS A5 (mock mode, seeds 1-15 x 3 scenarios).

Records or verifies bit-for-bit identity of A5 metrics before and after PPO edits.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.coordination.orchestrator import CONFIGS, DACAOrchestrator

SCENARIOS = ["logistics", "inspection", "search_rescue"]
PROFILE = "oscillatory"
SEEDS = list(range(1, 16))
MAX_STEPS = 200
DEFAULT_GOLDEN_PATH = ROOT / "checkpoints" / "ppo" / "golden_A5_mock.json"

TRACKED_FIELDS = [
    "config",
    "scenario",
    "profile",
    "seed",
    "success_rate",
    "steps",
    "switch_count",
    "tokens",
    "cloud_total_tokens",
    "device_total_tokens",
    "api_calls",
    "cloud_planning_calls",
    "device_planning_calls",
    "communication_steps",
    "paper_communication_steps",
    "communication_step_breakdown",
    "hallucination_stats",
    "tfr",
    "cfr",
    "replanning_count",
]


def run_single_a5_mock(scenario: str, seed: int, quiet: bool = True) -> dict[str, Any]:
    """Run one A5 mock episode with isolated cache and experience store."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        orch = DACAOrchestrator(
            scenario=scenario,
            network_profile=PROFILE,
            seed=seed,
            config=CONFIGS["A5"],
            max_steps=MAX_STEPS,
        )
        orch.cloud_llm.config["use_mock"] = True
        orch.cloud_llm.config["cache_dir"] = str(tmp_path / "cache")
        if hasattr(orch, "experience_store") and orch.experience_store is not None:
            orch.experience_store.store_path = str(tmp_path / "exp.json")
            orch.experience_store._entries.clear()
        for dc in orch.device_llms.values():
            dc.config["use_mock"] = True
            dc.config["cache_dir"] = str(tmp_path / "cache")

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = orch.run()
        else:
            metrics = orch.run()

    raw = metrics.to_dict()
    return {k: raw[k] for k in TRACKED_FIELDS}


def collect_golden_records(quiet: bool = True) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        succs: list[float] = []
        for seed in SEEDS:
            rec = run_single_a5_mock(scenario, seed, quiet=quiet)
            records.append(rec)
            succs.append(float(rec["success_rate"]))
        mean_succ = sum(succs) / len(succs)
        print(f"  {scenario:14s}: mean success = {mean_succ:6.2f}% ({len(SEEDS)} seeds)")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Record or verify A5 mock golden baseline.")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Write golden baseline JSON instead of verifying against it.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="Path to golden baseline JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Do not suppress per-step orchestrator stdout.",
    )
    args = parser.parse_args()

    if args.record:
        print(f"Recording A5 golden baseline (mock mode, {len(SCENARIOS) * len(SEEDS)} runs)...")
        records = collect_golden_records(quiet=not args.verbose)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": "A5",
            "network_profile": PROFILE,
            "max_steps": MAX_STEPS,
            "scenarios": SCENARIOS,
            "seeds": SEEDS,
            "tracked_fields": TRACKED_FIELDS,
            "records": records,
        }
        args.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved golden baseline ({len(records)} records) to {args.path}")
        return 0

    if not args.path.exists():
        print(f"ERROR: Golden baseline not found at {args.path}. Run with --record first.", file=sys.stderr)
        return 2

    expected_payload = json.loads(args.path.read_text(encoding="utf-8"))
    expected = expected_payload["records"]

    print(f"Verifying A5 against golden baseline at {args.path}...")
    actual = collect_golden_records(quiet=not args.verbose)

    if len(actual) != len(expected):
        print(f"FAIL: record count mismatch ({len(actual)} vs {len(expected)})", file=sys.stderr)
        return 1

    mismatches = []
    for exp, act in zip(expected, actual):
        if exp != act:
            diffs = {
                k: (exp.get(k), act.get(k))
                for k in TRACKED_FIELDS
                if exp.get(k) != act.get(k)
            }
            mismatches.append((exp["scenario"], exp["seed"], diffs))

    if mismatches:
        print(f"FAIL: {len(mismatches)}/{len(expected)} runs differed from golden baseline:", file=sys.stderr)
        for scenario, seed, diffs in mismatches[:10]:
            print(f"  {scenario} seed={seed}: {diffs}", file=sys.stderr)
        return 1

    print(f"PASS: All {len(actual)}/{len(expected)} runs match golden_A5_mock.json bit-for-bit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
