"""p-memory 接线层的最小回归：衰减策略映射、知识域解析、笔记域归属。"""

from astrbot_plugin_angel_memory.core.component_factory import ComponentFactory
from astrbot_plugin_angel_memory.core.services.note_index_service import (
    NoteIndexService,
)
from astrbot_plugin_angel_memory.pmemory.config import (
    normalize_domain,
    read_scopes,
)


def test_decay_policy_matches_builtin_three_tier_semantics():
    policy = ComponentFactory._build_decay_policy()
    assert policy["tier0_threshold"] == 3.0
    assert policy["tier1_threshold"] == 10.0
    assert policy["useful_score_boost"] == 2.5
    assert policy["strength_boost"] == 1
    assert policy["tier0_cycle_days"] == 3
    assert policy["tier1_threshold"] > policy["tier0_threshold"]


def test_read_scopes_matches_legacy_visibility():
    assert read_scopes("public") == ["public"]
    assert read_scopes("恋爱") == ["恋爱", "public"]


def test_normalize_domain_accepts_key_and_chinese_dir():
    assert normalize_domain("gi") == "gi"
    assert normalize_domain("原神") == "gi"
    assert normalize_domain("不存在的域") is None


def test_domain_for_path_groups_by_first_level_directory(tmp_path):
    raw = tmp_path
    original = raw / "原神"
    original.mkdir()
    note = original / "角色.md"
    note.write_text("# 角色", encoding="utf-8")

    assert NoteIndexService.domain_for_path(note, raw) == "gi"
    assert NoteIndexService.domain_for_path(tmp_path / "别处" / "x.md", raw) is None


def test_get_vectors_maps_ids_and_skips_missing():
    import asyncio

    from astrbot_plugin_angel_memory.core.memory_runtime.pmemory_runtime import (
        PMemoryMemoryRuntime,
    )

    class _Store:
        def __init__(self):
            self.asked = None

        def vectors(self, ids):
            self.asked = list(ids)
            return [
                {"id": 12, "vector": [0.5, 0.5]},
                {"id": "bad"},
                {"id": 99, "vector": [1.0]},
            ]

    store = _Store()
    runtime = PMemoryMemoryRuntime(store)

    got = asyncio.run(runtime.get_vectors(["12", "13", "not-a-number"]))

    assert store.asked == [12, 13]
    assert got == {"12": [0.5, 0.5]}


def test_memory_store_vectors_tolerates_old_library():
    from astrbot_plugin_angel_memory.pmemory.memory import MemoryStore

    class _Embeddings:
        pass

    class _Kb:
        embeddings = _Embeddings()

    class _Store:
        space_id = "angel-x-1024"
        kb = _Kb()

    assert MemoryStore(store=_Store()).vectors([1, 2]) == []


def test_apply_retirement_decisions_skips_failed_pin():
    import asyncio

    from astrbot_plugin_angel_memory.core.memory_runtime.pmemory_runtime import (
        PMemoryMemoryRuntime,
    )

    class _Store:
        def delete(self, ids):
            return len(ids)

        def pin(self, memory_id):
            if memory_id == "2":
                raise RuntimeError("pin failed")
            return True

    runtime = PMemoryMemoryRuntime(_Store())

    got = asyncio.run(runtime.apply_retirement_decisions(["1"], ["2", "3"]))

    assert got == {"deleted": 1, "promoted": 1}
