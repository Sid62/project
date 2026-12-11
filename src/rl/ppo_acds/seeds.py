"""Strict seed partition and leakage guards (§6)."""

from __future__ import annotations

from typing import Iterable

SCENARIOS = ("logistics", "inspection", "search_rescue")

OFFICIAL_EVAL_SEEDS = tuple(range(1, 16))      # 1..15 (paper evaluation, never train/tune)
TRAIN_SEEDS = tuple(range(1001, 4000))         # 1001..3999 (training rollouts / BC)
VAL_SEEDS = tuple(range(5001, 5031))           # 5001..5030 (checkpoint selection / tuning)
TEST_SEEDS = tuple(range(9001, 9101))          # 9001..9100 (held-out promotion gate)

_FORBIDDEN_FOR_TRAIN_VAL = set(OFFICIAL_EVAL_SEEDS) | set(TEST_SEEDS)


def assert_valid_train_val_seeds(seeds: Iterable[int], label: str = "train/val") -> None:
    """Assert at runtime that no training/validation seed falls in 1..15 or 9001..9100."""
    seed_set = set(int(s) for s in seeds)
    overlap = sorted(seed_set & _FORBIDDEN_FOR_TRAIN_VAL)
    if overlap:
        raise ValueError(
            f"Seed leakage detected in {label}: forbidden seeds {overlap[:10]} "
            f"(must never overlap official 1-15 or held-out test 9001-9100)"
        )
