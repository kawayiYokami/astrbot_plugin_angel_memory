"""睡眠淘汰审查分批规划的单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

_MODULE_PATH = Path(__file__).resolve().parents[1] / "core" / "services" / "sleep_batching.py"
_spec = importlib.util.spec_from_file_location("sleep_batching_under_test", _MODULE_PATH)
_batching = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_batching)
plan_review_batches = _batching.plan_review_batches


def _memory(memory_id: str):
    return SimpleNamespace(id=memory_id, judgment=f"判断-{memory_id}")


def test_empty_candidates_return_no_batches():
    assert plan_review_batches([], {}) == []


def test_without_vectors_splits_in_order():
    memories = [_memory(f"m{i}") for i in range(5)]

    batches = plan_review_batches(memories, {}, batch_size=2)

    assert [[m.id for m in batch] for batch in batches] == [["m0", "m1"], ["m2", "m3"], ["m4"]]


def test_similar_candidates_stay_in_one_batch():
    vectors = {
        "a1": [1.0, 0.0, 0.0],
        "a2": [0.99, 0.05, 0.0],
        "a3": [0.98, 0.02, 0.0],
        "b1": [0.0, 1.0, 0.0],
        "b2": [0.0, 0.99, 0.02],
    }
    memories = [_memory(key) for key in ["a1", "b1", "a2", "b2", "a3"]]

    batches = plan_review_batches(memories, vectors, batch_size=3)

    groups = {frozenset(m.id for m in batch) for batch in batches}
    assert frozenset({"a1", "a2", "a3"}) in groups
    assert frozenset({"b1", "b2"}) in groups


def test_batch_never_exceeds_size():
    vectors = {f"m{i}": [1.0, 0.0] for i in range(10)}
    memories = [_memory(f"m{i}") for i in range(10)]

    batches = plan_review_batches(memories, vectors, batch_size=4)

    assert all(len(batch) <= 4 for batch in batches)
    assert sorted(m.id for batch in batches for m in batch) == sorted(m.id for m in memories)


def test_missing_vectors_fill_into_batches():
    memories = [_memory("a"), _memory("b"), _memory("c")]

    batches = plan_review_batches(memories, {"a": [1.0, 0.0]}, batch_size=2)

    assert sorted(m.id for batch in batches for m in batch) == ["a", "b", "c"]
    assert all(len(batch) <= 2 for batch in batches)


def test_zero_and_mismatched_vectors_treated_as_singletons():
    memories = [_memory("a"), _memory("b"), _memory("c")]
    vectors = {"a": [0.0, 0.0], "b": [1.0, 0.0, 0.0], "c": [1.0, 0.0]}

    batches = plan_review_batches(memories, vectors, batch_size=2)

    assert sorted(m.id for batch in batches for m in batch) == ["a", "b", "c"]


def test_plan_is_deterministic():
    vectors = {f"m{i}": [float(i), 1.0, 0.5] for i in range(6)}
    memories = [_memory(f"m{i}") for i in range(6)]

    first = [[m.id for m in batch] for batch in plan_review_batches(memories, vectors, batch_size=3)]
    second = [[m.id for m in batch] for batch in plan_review_batches(memories, vectors, batch_size=3)]

    assert first == second


def test_malformed_vectors_treated_as_singletons():
    memories = [_memory("a"), _memory("b")]
    vectors = {"a": ["oops"], "b": [1.0, 0.0]}

    batches = plan_review_batches(memories, vectors, batch_size=2)

    assert sorted(m.id for batch in batches for m in batch) == ["a", "b"]
