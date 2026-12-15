"""睡眠回收编排测试：衰减 -> 取候选 -> 审查 -> 应用裁决。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def _install_astrbot_stubs() -> None:
    if "astrbot" not in sys.modules:
        sys.modules["astrbot"] = types.ModuleType("astrbot")

    api = sys.modules.get("astrbot.api")
    if api is None:
        api = types.ModuleType("astrbot.api")
        sys.modules["astrbot.api"] = api
    if not hasattr(api, "logger"):
        api.logger = logging.getLogger("astrbot-test")

    if "astrbot.api.event" not in sys.modules:
        event = types.ModuleType("astrbot.api.event")

        class AstrMessageEvent:
            pass

        event.AstrMessageEvent = AstrMessageEvent
        sys.modules["astrbot.api.event"] = event

    if "astrbot.api.provider" not in sys.modules:
        provider_module = types.ModuleType("astrbot.api.provider")

        class ProviderRequest:
            pass

        provider_module.ProviderRequest = ProviderRequest
        sys.modules["astrbot.api.provider"] = provider_module

    if "astrbot.core.agent.message" not in sys.modules:
        sys.modules.setdefault("astrbot.core", types.ModuleType("astrbot.core"))
        sys.modules.setdefault("astrbot.core.agent", types.ModuleType("astrbot.core.agent"))
        message = types.ModuleType("astrbot.core.agent.message")

        class TextPart:
            def __init__(self, text: str = ""):
                self.text = text

        message.TextPart = TextPart
        sys.modules["astrbot.core.agent.message"] = message


_install_astrbot_stubs()

PACKAGE_NAME = "astrbot_plugin_angel_memory"
if PACKAGE_NAME not in sys.modules:
    package = types.ModuleType(PACKAGE_NAME)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[PACKAGE_NAME] = package

CORE_PACKAGE = f"{PACKAGE_NAME}.core"
if CORE_PACKAGE not in sys.modules:
    package = types.ModuleType(CORE_PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "core")]
    sys.modules[CORE_PACKAGE] = package

SERVICES_PACKAGE = f"{CORE_PACKAGE}.services"
if SERVICES_PACKAGE not in sys.modules:
    package = types.ModuleType(SERVICES_PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "core" / "services")]
    sys.modules[SERVICES_PACKAGE] = package

from astrbot_plugin_angel_memory.core.services.sleep_maintenance_service import (
    SleepMaintenanceService,
)
from astrbot_plugin_angel_memory.core.services.sleep_service import DeepMindSleepService
from astrbot_plugin_angel_memory.llm_memory.models.data_models import (
    BaseMemory,
    MemoryType,
)

_SHORT_ID_PATTERN = re.compile(r"- id:(m\d+-\S+)")


class _FakeProvider:
    """按提示词里的清单编号动态生成裁决，避免测试依赖短 id 的具体形态。"""

    def __init__(self, responder=None):
        self.responder = responder

    async def text_chat(self, prompt: str, system_prompt: str | None = None):
        text = self.responder(prompt) if self.responder else ""
        return SimpleNamespace(completion_text=text)


class _FakeContext:
    def __init__(self, provider):
        self.provider = provider

    def get_provider_by_id(self, provider_id: str):
        return self.provider


class _FakeMemorySystem:
    def __init__(self, candidates):
        self.candidates = list(candidates)
        self.decay_calls = 0
        self.list_calls = 0
        self.applied = []
        self.vectors = {}

    async def decay_tier0_memories(self):
        self.decay_calls += 1
        return len(self.candidates)

    async def list_retirement_candidates(self):
        self.list_calls += 1
        return list(self.candidates)

    async def get_vectors(self, memory_ids):
        return {mid: self.vectors[mid] for mid in memory_ids if mid in self.vectors}

    async def apply_retirement_decisions(self, delete_ids, keep_ids):
        self.applied.append((list(delete_ids), list(keep_ids)))
        return {"deleted": len(delete_ids), "promoted": len(keep_ids)}


class _FakeTraceStore:
    def __init__(self):
        self.records = []

    async def append(self, record):
        self.records.append(record)
        return record


class _FakeDeepMind:
    def __init__(self, memory_system, provider):
        self.memory_system = memory_system
        self.logger = logging.getLogger("sleep-flow-test")
        self.provider_id = "provider-a"
        self.context = _FakeContext(provider)
        self.trace_store = _FakeTraceStore()
        self.plugin_context = None

    def is_enabled(self):
        return True


def _memory(memory_id: str) -> BaseMemory:
    return BaseMemory(
        memory_type=MemoryType.KNOWLEDGE,
        judgment=f"判断-{memory_id}",
        reasoning="依据",
        tags=["测试"],
        id=memory_id,
        strength=0,
        is_active=False,
    )


def _verdict_responder(verdicts):
    def responder(prompt: str) -> str:
        listing = prompt.split("# 记忆清单", 1)[-1]
        ids = _SHORT_ID_PATTERN.findall(listing)
        decisions = [
            {"id": ids[index], "verdict": verdict}
            for index, verdict in enumerate(verdicts)
            if verdict and index < len(ids)
        ]
        return json.dumps({"decisions": decisions}, ensure_ascii=False)

    return responder


def _run(candidates, verdicts=()):
    memory_system = _FakeMemorySystem(candidates)
    deepmind = _FakeDeepMind(memory_system, _FakeProvider(_verdict_responder(verdicts)))
    service = DeepMindSleepService(deepmind)
    result = asyncio.run(service._recycle_memories())
    return memory_system, deepmind, result


def test_no_candidates_skips_review_and_apply():
    memory_system, _, result = _run([])

    assert memory_system.decay_calls == 1
    assert memory_system.list_calls == 1
    assert memory_system.applied == []
    assert result["candidates"] == 0


def test_keep_verdict_promotes_candidate():
    memory_system, _, result = _run([_memory("mem-0")], ["keep"])

    assert memory_system.applied == [([], ["mem-0"])]
    assert result["promoted"] == 1
    assert result["deleted"] == 0


def test_delete_verdict_removes_candidate():
    memory_system, _, result = _run([_memory("mem-0")], ["delete"])

    assert memory_system.applied == [(["mem-0"], [])]
    assert result["deleted"] == 1


def test_omitted_candidate_stays_untouched():
    memory_system, _, result = _run([_memory("mem-0"), _memory("mem-1")], ["keep", None])

    assert memory_system.applied == [([], ["mem-0"])]
    assert result["undecided"] == 1


def test_review_failure_skips_whole_batch():
    memory_system = _FakeMemorySystem([_memory("mem-0"), _memory("mem-1")])
    deepmind = _FakeDeepMind(memory_system, None)
    service = DeepMindSleepService(deepmind)

    result = asyncio.run(service._recycle_memories())

    assert memory_system.applied == []
    assert result["skipped"] is True
    assert result["deleted"] == 0
    assert result["promoted"] == 0


def test_empty_response_skips_whole_batch():
    memory_system = _FakeMemorySystem([_memory("mem-0")])
    deepmind = _FakeDeepMind(memory_system, _FakeProvider())
    service = DeepMindSleepService(deepmind)

    result = asyncio.run(service._recycle_memories())

    assert memory_system.applied == []
    assert result["skipped"] is True


class _FlakyProvider:
    """含 fail_marker 的批抛错，其余批整批判 delete。"""

    def __init__(self, fail_marker: str):
        self.fail_marker = fail_marker
        self.calls = 0

    async def text_chat(self, prompt: str, system_prompt: str | None = None):
        self.calls += 1
        if self.fail_marker in prompt:
            raise RuntimeError("boom")
        ids = re.findall(r"- id:(m\d+-\S+)", prompt)
        decisions = [{"id": short_id, "verdict": "delete"} for short_id in ids]
        return SimpleNamespace(completion_text=json.dumps({"decisions": decisions}, ensure_ascii=False))


def test_one_failed_batch_does_not_block_the_rest():
    memory_system = _FakeMemorySystem([_memory("mem-0"), _memory("mem-1"), _memory("mem-2")])
    deepmind = _FakeDeepMind(memory_system, _FlakyProvider("判断-mem-0"))
    service = DeepMindSleepService(deepmind)
    service.REVIEW_BATCH_SIZE = 2

    result = asyncio.run(service._recycle_memories())

    assert result["batches"] == 2
    assert result["failed_batches"] == 1
    assert result["skipped"] is False
    assert result["deleted"] == 1
    assert memory_system.applied == [(["mem-2"], [])]


def test_all_batches_failed_marks_skipped():
    memory_system = _FakeMemorySystem([_memory("mem-0"), _memory("mem-1"), _memory("mem-2")])
    deepmind = _FakeDeepMind(memory_system, _FlakyProvider("判断-"))
    service = DeepMindSleepService(deepmind)
    service.REVIEW_BATCH_SIZE = 2

    result = asyncio.run(service._recycle_memories())

    assert result["batches"] == 2
    assert result["failed_batches"] == 2
    assert result["skipped"] is True
    assert memory_system.applied == []


def test_failed_batch_keeps_prompt_for_trace():
    memory_system = _FakeMemorySystem([_memory("mem-0"), _memory("mem-1"), _memory("mem-2")])
    deepmind = _FakeDeepMind(memory_system, _FlakyProvider("判断-mem-0"))
    service = DeepMindSleepService(deepmind)
    service.REVIEW_BATCH_SIZE = 2

    result = asyncio.run(service._recycle_memories())

    assert "判断-mem-0" in result["prompt"]
    assert "判断-mem-2" in result["prompt"]
    assert "[批 1/2]" in result["prompt"]
    assert "（无响应）" in result["response"]
    assert result["error"]


class _FlakyApplyMemorySystem(_FakeMemorySystem):
    """裁决里出现 fail_marker 时 apply 抛错，模拟本地存储写入失败。"""

    def __init__(self, candidates, fail_marker: str):
        super().__init__(candidates)
        self.fail_marker = fail_marker

    async def apply_retirement_decisions(self, delete_ids, keep_ids):
        if any(self.fail_marker in memory_id for memory_id in list(delete_ids) + list(keep_ids)):
            raise RuntimeError("storage write failed")
        return await super().apply_retirement_decisions(delete_ids, keep_ids)


def test_apply_failure_does_not_block_the_rest():
    memory_system = _FlakyApplyMemorySystem(
        [_memory("mem-0"), _memory("mem-1"), _memory("mem-2")],
        "mem-0",
    )
    deepmind = _FakeDeepMind(
        memory_system,
        _FakeProvider(_verdict_responder(["delete", "delete", "delete"])),
    )
    service = DeepMindSleepService(deepmind)
    service.REVIEW_BATCH_SIZE = 2

    result = asyncio.run(service._recycle_memories())

    assert result["batches"] == 2
    assert result["failed_batches"] == 1
    assert result["skipped"] is False
    assert result["deleted"] == 1


class _BrokenVectorMemorySystem(_FakeMemorySystem):
    """读向量抛错（例如旧版 p-memory 没有该接口），分批仍要照跑。"""

    async def get_vectors(self, memory_ids):
        raise RuntimeError("p-memory too old")


def test_vector_read_failure_falls_back_to_order_batching():
    memory_system = _BrokenVectorMemorySystem(
        [_memory("mem-0"), _memory("mem-1"), _memory("mem-2")],
    )
    deepmind = _FakeDeepMind(
        memory_system,
        _FakeProvider(_verdict_responder(["delete", "delete", "delete"])),
    )
    service = DeepMindSleepService(deepmind)
    service.REVIEW_BATCH_SIZE = 2

    result = asyncio.run(service._recycle_memories())

    assert result["batches"] == 2
    assert result["failed_batches"] == 0
    assert result["deleted"] == 3
    assert result["error"] == ""


def test_manual_trigger_rejected_while_already_running():
    memory_system = _FakeMemorySystem([_memory("mem-0")])
    deepmind = _FakeDeepMind(memory_system, _FakeProvider(_verdict_responder(["delete"])))
    service = DeepMindSleepService(deepmind)

    async def scenario():
        await service._run_lock.acquire()
        try:
            return await service.sleep()
        finally:
            service._run_lock.release()

    ok = asyncio.run(scenario())

    assert ok is False
    assert service.last_result["status"] == "busy"
    # 撞上已在跑的整理时必须一条都不碰
    assert memory_system.decay_calls == 0
    assert memory_system.applied == []


def _live_short_id_responder(verdicts):
    """按当前 `- id:m0-xxxx` 清单格式解析，不受旧测试里反引号正则的影响。"""

    def responder(prompt: str) -> str:
        ids = re.findall(r"- id:(m\d+-\S+)", prompt)
        decisions = [
            {"id": ids[index], "verdict": verdict}
            for index, verdict in enumerate(verdicts)
            if verdict and index < len(ids)
        ]
        return json.dumps({"decisions": decisions}, ensure_ascii=False)

    return responder


def test_sleep_success_reports_counts_and_elapsed():
    memory_system = _FakeMemorySystem([_memory("mem-0"), _memory("mem-1")])
    deepmind = _FakeDeepMind(
        memory_system,
        _FakeProvider(_live_short_id_responder(["delete", "keep"])),
    )
    service = DeepMindSleepService(deepmind)

    ok = asyncio.run(service.sleep())

    result = service.last_result
    assert ok is True
    assert result["status"] == "success"
    assert result["candidates"] == 2
    assert result["deleted"] == 1
    assert result["promoted"] == 1
    assert result["elapsed_ms"] >= 0


def test_sleep_records_trace_with_summary():
    memory_system = _FakeMemorySystem([_memory("mem-0")])
    deepmind = _FakeDeepMind(memory_system, _FakeProvider(_verdict_responder(["delete"])))
    service = DeepMindSleepService(deepmind)
    result = asyncio.run(service._recycle_memories())

    asyncio.run(service._record_sleep_trace(result, start_time=0.0))

    record = deepmind.trace_store.records[0]
    assert record["type"] == "sleep"
    assert record["status"] == "success"
    assert record["summary"]["candidates"] == 1
    assert record["summary"]["deleted"] == 1
    assert "记忆清单" in record["prompt"]
    assert record["system_prompt"]
    assert "判断-mem-0" not in record["system_prompt"]


class _FakeReviewer:
    """直接按候选 id 给裁决，绕开提示词清单格式。"""

    def __init__(self, decisions):
        self._decisions = decisions

    async def review(self, candidates):
        return SimpleNamespace(
            decisions=dict(self._decisions),
            prompt="prompt",
            system_prompt="system_prompt",
            response="response",
        )


class _FakeMaintenanceService:
    def __init__(self, post_result):
        self.post_result = post_result
        self.pre_calls = 0
        self.post_calls = 0

    async def run_pre_consolidate(self):
        self.pre_calls += 1
        return "skipped"

    async def run_post_consolidate(self, cleanup_completed_at):
        self.post_calls += 1
        return dict(self.post_result)


def _service_with_post(decisions, post_result):
    memory_system = _FakeMemorySystem([_memory("mem-0")])
    deepmind = _FakeDeepMind(memory_system, _FakeProvider())
    service = DeepMindSleepService(deepmind)
    service.reviewer = _FakeReviewer(decisions)
    service.maintenance_service = _FakeMaintenanceService(post_result)
    return service


def test_backup_failure_surfaces_warning_without_changing_status():
    service = _service_with_post(
        {"mem-0": "delete"},
        {"status": "failed", "error": "OSError: disk full"},
    )

    ok = asyncio.run(service.sleep())

    result = service.last_result
    assert ok is True
    assert result["status"] == "success"
    assert "每日备份失败" in result["warning"]
    assert "disk full" in result["warning"]
    # 回收阶段已完成的计数不能因备份失败而丢
    assert result["candidates"] == 1
    assert result["deleted"] == 1
    assert result["elapsed_ms"] >= 0


def test_backup_skipped_does_not_emit_warning():
    service = _service_with_post(
        {"mem-0": "keep"},
        {"status": "skipped", "error": ""},
    )

    ok = asyncio.run(service.sleep())

    result = service.last_result
    assert ok is True
    assert result["status"] == "success"
    assert result["warning"] == ""


def test_backup_success_does_not_emit_warning():
    service = _service_with_post(
        {"mem-0": "keep"},
        {"status": "success", "error": ""},
    )

    ok = asyncio.run(service.sleep())

    assert ok is True
    assert service.last_result["warning"] == ""


def test_post_consolidate_reports_failed_with_short_summary(tmp_path):
    class _Ctx:
        def get_memory_center_dir(self):
            return tmp_path

        def get_component(self, name):
            return None

    deepmind = SimpleNamespace(
        plugin_context=_Ctx(),
        logger=logging.getLogger("maint-test"),
    )
    service = SleepMaintenanceService(deepmind)

    async def boom(state):
        raise OSError("disk full while writing backup")

    service._task_daily_json_backup = boom

    result = asyncio.run(service.run_post_consolidate(cleanup_completed_at=123.0))

    assert result["status"] == "failed"
    assert "disk full" in result["error"]
    assert len(result["error"]) <= 200


def test_post_consolidate_skips_when_context_missing():
    deepmind = SimpleNamespace(
        plugin_context=None,
        logger=logging.getLogger("maint-test"),
    )
    service = SleepMaintenanceService(deepmind)

    result = asyncio.run(service.run_post_consolidate(cleanup_completed_at=1.0))

    assert result == {"status": "skipped", "error": ""}
