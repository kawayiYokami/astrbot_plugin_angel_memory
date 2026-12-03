from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from ...llm_memory.models.data_models import BaseMemory
from ...llm_memory.service.memory_retirement_reviewer import (
    MemoryRetirementReviewer,
    RetirementReviewError,
)
from .sleep_maintenance_service import SleepMaintenanceService


class DeepMindSleepService:
    """DeepMind 的睡眠巩固职责。"""

    def __init__(self, deepmind):
        self.deepmind = deepmind
        self.maintenance_service = SleepMaintenanceService(deepmind)
        self.reviewer = MemoryRetirementReviewer(
            context=getattr(deepmind, "context", None),
            provider_id=getattr(deepmind, "provider_id", ""),
            logger=getattr(deepmind, "logger", None),
            timeout_provider=self._read_review_timeout,
        )
        # 同一时刻只允许一次整理：定时调度与手动触发共用这把锁
        self._run_lock = asyncio.Lock()
        # 最近一次 sleep() 的结构化结果，供手动触发接口回报
        self.last_result: dict[str, Any] | None = None

    def _read_review_timeout(self) -> Any:
        """现读审查超时配置 sleep_retirement.review_timeout_seconds。"""
        deepmind = self.deepmind
        default = MemoryRetirementReviewer.REVIEW_TIMEOUT_SECONDS
        reader = getattr(deepmind, "_read_group_value", None)
        if callable(reader):
            return reader("sleep_retirement", "review_timeout_seconds", default)
        plugin_context = getattr(deepmind, "plugin_context", None)
        if plugin_context is not None:
            try:
                group = plugin_context.get_config("sleep_retirement", {}) or {}
            except Exception:
                group = {}
            if isinstance(group, dict) and "review_timeout_seconds" in group:
                return group.get("review_timeout_seconds")
        return default

    async def sleep(self) -> bool:
        """睡眠整理统一入口；正在整理时直接拒绝，不并发执行。"""
        if self._run_lock.locked():
            self.deepmind.logger.info("[睡眠] 跳过（正在整理中）")
            self.last_result = {
                "status": "busy",
                "ok": False,
                "message": "正在整理中，请稍后再试",
                "candidates": 0,
                "deleted": 0,
                "promoted": 0,
                "undecided": 0,
                "skipped": False,
                "elapsed_ms": 0,
                "error": "",
                "warning": "",
            }
            return False
        async with self._run_lock:
            return await self._run_sleep()

    async def _run_sleep(self) -> bool:
        deepmind = self.deepmind
        start_time = time.time()
        if not deepmind.is_enabled():
            self._finish("disabled", start_time, message="记忆系统未启用")
            return False
        if deepmind.memory_system is None:
            deepmind.logger.error("[睡眠] 失败（记忆系统不可用）")
            self._finish("unavailable", start_time, message="记忆系统不可用")
            return False

        recycle_result: dict[str, Any] | None = None
        try:
            deepmind.logger.debug("[睡眠] 阶段=前置维护 开始")
            await self.maintenance_service.run_pre_consolidate()
            deepmind.logger.debug("[睡眠] 阶段=前置维护 完成")

            deepmind.logger.debug("[睡眠] 阶段=记忆回收 开始")
            recycle_result = await self._recycle_memories()
            deepmind.logger.debug("[睡眠] 阶段=记忆回收 完成")

            cleanup_completed_at = time.time()
            deepmind.logger.debug("[睡眠] 阶段=后置维护 开始")
            post_result = await self.maintenance_service.run_post_consolidate(cleanup_completed_at=cleanup_completed_at)
            deepmind.logger.debug("[睡眠] 阶段=后置维护 完成")

            await self._record_sleep_trace(recycle_result, start_time)
            status = "skipped" if recycle_result.get("skipped") else "success"
            warning = ""
            if status in {"success", "skipped"} and str(post_result.get("status", "")) == "failed":
                detail = str(post_result.get("error", "") or "").strip()
                warning = f"整理已完成，但每日备份失败：{detail}" if detail else "整理已完成，但每日备份失败"
            self._finish(status, start_time, recycle_result=recycle_result, warning=warning)
            return True
        except Exception as e:
            elapsed_time = time.time() - start_time
            deepmind.logger.error(f"记忆巩固失败（耗时 {elapsed_time:.2f} 秒）: {e}", exc_info=True)
            self._finish("failed", start_time, recycle_result=recycle_result, error=str(e))
            return False

    def _finish(
        self,
        status: str,
        start_time: float,
        *,
        recycle_result: dict[str, Any] | None = None,
        error: str = "",
        message: str = "",
        warning: str = "",
    ) -> None:
        rec = recycle_result or {}
        self.last_result = {
            "status": status,
            "ok": status in {"success", "skipped"},
            "message": message,
            "candidates": int(rec.get("candidates", 0) or 0),
            "deleted": int(rec.get("deleted", 0) or 0),
            "promoted": int(rec.get("promoted", 0) or 0),
            "undecided": int(rec.get("undecided", 0) or 0),
            "skipped": bool(rec.get("skipped", False)),
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "error": error or str(rec.get("error", "") or ""),
            "warning": warning,
        }

    async def _recycle_memories(self) -> dict[str, Any]:
        """衰减 -> 取候选 -> 审查 -> 应用裁决。审查失败时整批跳过。"""
        deepmind = self.deepmind
        await deepmind.memory_system.decay_tier0_memories()

        candidates = await deepmind.memory_system.list_retirement_candidates()
        if not candidates:
            deepmind.logger.info("[淘汰审查] 跳过（无候选）")
            return self._empty_recycle_result()

        deepmind.logger.debug(f"[淘汰审查] 开始 候选数={len(candidates)}")
        review_start = time.time()
        try:
            outcome = await self.reviewer.review(candidates)
        except RetirementReviewError as e:
            cost_ms = int((time.time() - review_start) * 1000)
            deepmind.logger.error(
                f"[淘汰审查] 失败 候选数={len(candidates)} 本次整批跳过，不删除任何记忆 耗时毫秒={cost_ms} 异常={e}",
                exc_info=True,
            )
            return {
                "candidates": len(candidates),
                "deleted": 0,
                "promoted": 0,
                "undecided": 0,
                "skipped": True,
                "cost_ms": cost_ms,
                "prompt": e.prompt,
                "system_prompt": e.system_prompt,
                "response": e.response,
                "error": str(e),
            }

        delete_ids, keep_ids, undecided = self._split_decisions(candidates, outcome.decisions)
        result = await deepmind.memory_system.apply_retirement_decisions(delete_ids, keep_ids)
        cost_ms = int((time.time() - review_start) * 1000)
        deepmind.logger.info(
            f"[淘汰审查] 完成 候选数={len(candidates)} 判删={len(delete_ids)} "
            f"判留={len(keep_ids)} 悬而不决={len(undecided)} 耗时毫秒={cost_ms}"
        )
        return {
            "candidates": len(candidates),
            "deleted": int(result.get("deleted", 0) or 0),
            "promoted": int(result.get("promoted", 0) or 0),
            "undecided": len(undecided),
            "skipped": False,
            "cost_ms": cost_ms,
            "prompt": outcome.prompt,
            "system_prompt": outcome.system_prompt,
            "response": outcome.response,
            "error": "",
        }

    @staticmethod
    def _split_decisions(
        candidates: Sequence[BaseMemory],
        decisions: dict[str, str],
    ) -> tuple[list[str], list[str], list[str]]:
        """按裁决表拆分候选：删除、永久化、悬而不决。"""
        delete_ids: list[str] = []
        keep_ids: list[str] = []
        undecided: list[str] = []
        for memory in candidates:
            memory_id = str(getattr(memory, "id", "") or "")
            if not memory_id:
                continue
            verdict = decisions.get(memory_id)
            if verdict == "delete":
                delete_ids.append(memory_id)
            elif verdict == "keep":
                keep_ids.append(memory_id)
            else:
                undecided.append(memory_id)
        return delete_ids, keep_ids, undecided

    @staticmethod
    def _empty_recycle_result() -> dict[str, Any]:
        return {
            "candidates": 0,
            "deleted": 0,
            "promoted": 0,
            "undecided": 0,
            "skipped": False,
            "cost_ms": 0,
            "prompt": "",
            "system_prompt": "",
            "response": "",
            "error": "",
        }

    async def _record_sleep_trace(
        self,
        recycle_result: dict[str, Any],
        start_time: float,
    ) -> None:
        """把本轮睡眠的审查过程追加到持久化追踪文件。"""
        deepmind = self.deepmind
        trace_store = getattr(deepmind, "trace_store", None)
        if trace_store is None:
            return
        try:
            await trace_store.append(
                {
                    "type": "sleep",
                    "status": "failed" if recycle_result.get("skipped") else "success",
                    "provider_id": getattr(deepmind, "provider_id", ""),
                    "prompt": recycle_result.get("prompt", ""),
                    "system_prompt": recycle_result.get("system_prompt", ""),
                    "response": recycle_result.get("response", ""),
                    "error": recycle_result.get("error", ""),
                    "summary": {
                        "candidates": int(recycle_result.get("candidates", 0) or 0),
                        "deleted": int(recycle_result.get("deleted", 0) or 0),
                        "promoted": int(recycle_result.get("promoted", 0) or 0),
                        "undecided": int(recycle_result.get("undecided", 0) or 0),
                        "review_skipped": bool(recycle_result.get("skipped", False)),
                        "review_cost_ms": int(recycle_result.get("cost_ms", 0) or 0),
                        "sleep_cost_ms": int((time.time() - start_time) * 1000),
                    },
                }
            )
        except Exception as e:
            deepmind.logger.warning(f"[过程追踪] 睡眠记录落盘失败: {e}")
