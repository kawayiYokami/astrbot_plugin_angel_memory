"""睡眠调度时刻测试：每天 04:00 触发一次，同日不重复，不做启动补偿。"""

from __future__ import annotations

import asyncio
import datetime
import logging
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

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

from astrbot_plugin_angel_memory.core.deepmind import DeepMind
from astrbot_plugin_angel_memory.core.sleep_schedule import (
    seconds_until_next_sleep,
    should_run_sleep,
    today_key,
)


def test_next_sleep_is_same_day_before_four():
    now = datetime.datetime(2026, 9, 10, 3, 0, 0)

    assert seconds_until_next_sleep(now.timestamp()) == pytest.approx(3600, abs=1)


def test_next_sleep_rolls_to_tomorrow_after_four():
    now = datetime.datetime(2026, 9, 10, 5, 30, 0)

    assert seconds_until_next_sleep(now.timestamp()) == pytest.approx(22.5 * 3600, abs=1)


def test_next_sleep_at_exact_four_rolls_to_tomorrow():
    now = datetime.datetime(2026, 9, 10, 4, 0, 0)

    assert seconds_until_next_sleep(now.timestamp()) == pytest.approx(86400, abs=1)


def test_next_sleep_never_returns_zero():
    now = datetime.datetime(2026, 9, 10, 4, 0, 0)

    assert seconds_until_next_sleep(now.timestamp()) > 0


def test_should_run_sleep_blocks_same_day():
    today = today_key()

    assert should_run_sleep("") is True
    assert should_run_sleep(today) is False
    assert should_run_sleep("2000-01-01") is True


def test_today_key_is_date_only():
    assert today_key() == time.strftime("%Y-%m-%d", time.localtime())


class _FakeSleepService:
    """按预设序列返回状态；记录调用次数。"""

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = 0
        self.last_result = None

    async def sleep(self):
        index = min(self.calls, len(self.statuses) - 1)
        status = self.statuses[index]
        self.calls += 1
        self.last_result = {"status": status}
        return status != "busy"


def _scheduled_deepmind(service, retry_wait=0.001):
    fake = SimpleNamespace(
        _last_sleep_day="",
        _sleep_stop_event=asyncio.Event(),
        sleep_service=service,
        logger=logging.getLogger("sleep-scheduler-test"),
    )
    fake.SLEEP_MAX_RETRIES = 10
    fake.SLEEP_RETRY_WAIT_SECONDS = retry_wait
    return fake


def test_busy_does_not_mark_today_but_retry_success_does():
    service = _FakeSleepService(["busy", "success"])
    fake = _scheduled_deepmind(service)

    asyncio.run(DeepMind._run_scheduled_sleep(fake))

    assert service.calls == 2
    assert fake._last_sleep_day == today_key()


def test_all_busy_gives_up_without_marking_today():
    service = _FakeSleepService(["busy"])
    fake = _scheduled_deepmind(service)
    fake.SLEEP_MAX_RETRIES = 2

    asyncio.run(DeepMind._run_scheduled_sleep(fake))

    # 初始 1 次 + 重试 2 次，全程撞锁
    assert service.calls == 3
    assert fake._last_sleep_day == ""


def test_stop_event_aborts_retry_wait():
    service = _FakeSleepService(["busy"])
    fake = _scheduled_deepmind(service, retry_wait=30)
    fake._sleep_stop_event.set()  # 模拟停机：等待应立刻返回而不是真等 30 秒

    started = time.monotonic()
    asyncio.run(DeepMind._run_scheduled_sleep(fake))
    elapsed = time.monotonic() - started

    assert service.calls == 1
    assert fake._last_sleep_day == ""
    assert elapsed < 5
