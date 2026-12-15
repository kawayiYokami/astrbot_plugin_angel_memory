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
from .sleep_batching import plan_review_batches
from .sleep_maintenance_service import SleepMaintenanceService


class DeepMindSleepService:
    """DeepMind 的睡眠巩固职责。"""

    # 每批送审的候选条数：默认值与上下限
    REVIEW_BATCH_SIZE = 40
    MIN_REVIEW_BATCH_SIZE = 1
    MAX_REVIEW_BATCH_SIZE = 200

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

    def _read_review_batch_size(self) -> int:
        """现读每批审查条数 sleep_retirement.review_batch_size，钳到合法区间。"""
        deepmind = self.deepmind
        default = self.REVIEW_BATCH_SIZE
        raw: Any = None
        reader = getattr(deepmind, "_read_group_value", None)
        if callable(reader):
            raw = reader("sleep_retirement", "review_batch_size", default)
        else:
            plugin_context = getattr(deepmind, "plugin_context", None)
            if plugin_context is not None:
                try:
                    group = plugin_context.get_config("sleep_retirement", {}) or {}
                except Exception:
                    group = {}
                if isinstance(group, dict) and "review_batch_size" in group:
                    raw = group.get("review_batch_size")
        if raw is None:
            return default
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return default
        return max(self.MIN_REVIEW_BATCH_SIZE, min(self.MAX_REVIEW_BATCH_SIZE, value))

    async def _load_candidate_vectors(self, candidates: Sequence[BaseMemory]) -> dict[str, list[float]]:
        """取候选的向量用于分批聚类；取不到就退回按顺序分批，不报错。"""
        getter = getattr(self.deepmind.memory_system, "get_vectors", None)
        if not callable(getter):
            return {}
        memory_ids = [str(getattr(memory, "id", "") or "") for memory in candidates]
        try:
            vectors = await getter([memory_id for memory_id in memory_ids if memory_id])
        except Exception:
            self.deepmind.logger.info("[淘汰审查] 读不到候选向量，按顺序分批")
            return {}
        return dict(vectors or {})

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
                "failed_batches": 0,
                "batches": 0,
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
            "failed_batches": int(rec.get("failed_batches", 0) or 0),
            "batches": int(rec.get("batches", 0) or 0),
            "elapsed_ms": int((time.time() - start_time) * 1000),
            "error": error or str(rec.get("error", "") or ""),
            "warning": warning,
        }

    async def _recycle_memories(self) -> dict[str, Any]:
        """衰减 -> 取候选 -> 按批审查 -> 应用裁决。单批失败只跳过该批，其余批照常落地。"""
        deepmind = self.deepmind
        await deepmind.memory_system.decay_tier0_memories()

        candidates = await deepmind.memory_system.list_retirement_candidates()
        if not candidates:
            deepmind.logger.info("[淘汰审查] 跳过（无候选）")
            return self._empty_recycle_result()

        vectors = await self._load_candidate_vectors(candidates)
        batches = plan_review_batches(
            candidates,
            vectors,
            batch_size=self._read_review_batch_size(),
        )
        deepmind.logger.debug(f"[淘汰审查] 开始 候选数={len(candidates)} 批数={len(batches)}")

        review_start = time.time()
        deleted = 0
        promoted = 0
        undecided = 0
        failed = 0
        errors: list[str] = []
        prompts: list[str] = []
        responses: list[str] = []
        system_prompt = ""
        for index, batch in enumerate(batches, start=1):
            label = f"[批 {index}/{len(batches)}]"
            try:
                outcome = await self.reviewer.review(batch)
            except RetirementReviewError as e:
                failed += 1
                errors.append(f"{label} {e}")
                if e.prompt:
                    prompts.append(f"{label}\n{e.prompt}")
                if e.response:
                    responses.append(f"{label}\n{e.response}")
                else:
                    responses.append(f"{label}\n（无响应）")
                system_prompt = e.system_prompt or system_prompt
                deepmind.logger.error(
                    f"[淘汰审查] 失败 批={index}/{len(batches)} 候选数={len(batch)} "
                    f"本批跳过，不删除该批任何记忆 异常={e}",
                    exc_info=True,
                )
                continue
            except Exception as e:
                failed += 1
                errors.append(f"{label} {e}")
                responses.append(f"{label}\n（无响应）")
                deepmind.logger.error(
                    f"[淘汰审查] 失败 批={index}/{len(batches)} 候选数={len(batch)} "
                    f"本批跳过，不删除该批任何记忆 异常={e}",
                    exc_info=True,
                )
                continue

            delete_ids, keep_ids, batch_undecided = self._split_decisions(batch, outcome.decisions)
            prompts.append(f"{label}\n{outcome.prompt}")
            responses.append(f"{label}\n{outcome.response}")
            system_prompt = outcome.system_prompt or system_prompt
            try:
                applied = await deepmind.memory_system.apply_retirement_decisions(delete_ids, keep_ids)
            except Exception as e:
                failed += 1
                errors.append(f"{label} {e}")
                deepmind.logger.error(
                    f"[淘汰审查] 失败 批={index}/{len(batches)} 裁决落地失败 "
                    f"判删={len(delete_ids)} 判留={len(keep_ids)} 异常={e}",
                    exc_info=True,
                )
                continue
            deleted += int(applied.get("deleted", 0) or 0)
            promoted += int(applied.get("promoted", 0) or 0)
            undecided += len(batch_undecided)
            deepmind.logger.info(
                f"[淘汰审查] 批={index}/{len(batches)} 候选数={len(batch)} "
                f"判删={len(delete_ids)} 判留={len(keep_ids)} 悬而不决={len(batch_undecided)}"
            )

        cost_ms = int((time.time() - review_start) * 1000)
        deepmind.logger.info(
            f"[淘汰审查] 完成 候选数={len(candidates)} 批数={len(batches)} 失败批={failed} "
            f"判删={deleted} 判留={promoted} 悬而不决={undecided} 耗时毫秒={cost_ms}"
        )
        return {
            "candidates": len(candidates),
            "deleted": deleted,
            "promoted": promoted,
            "undecided": undecided,
            "skipped": failed == len(batches),
            "failed_batches": failed,
            "batches": len(batches),
            "cost_ms": cost_ms,
            "prompt": "\n\n".join(prompts),
            "system_prompt": system_prompt,
            "response": "\n\n".join(responses),
            "error": "; ".join(errors),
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
            "failed_batches": 0,
            "batches": 0,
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
                        "batches": int(recycle_result.get("batches", 0) or 0),
                        "failed_batches": int(recycle_result.get("failed_batches", 0) or 0),
                        "review_cost_ms": int(recycle_result.get("cost_ms", 0) or 0),
                        "sleep_cost_ms": int((time.time() - start_time) * 1000),
                    },
                }
            )
        except Exception as e:
            deepmind.logger.warning(f"[过程追踪] 睡眠记录落盘失败: {e}")
