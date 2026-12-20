"""调度时钟、故障边界和不依赖真实耗时的停止测试。"""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from .checkpoints import Saves, Snapshot
from .experiment import parse_config
from .pool import refill_from_database
from .schedule import Budget, Limits, RunSummary, duration_seconds
from .tasks import Tasks


def small():
    return parse_config(Path("xiaqi/configs/small.toml").read_bytes(), "1" * 32)


class ScheduleTest(unittest.IsolatedAsyncioTestCase):
    def test_duration_and_count(self):
        cfg = small()
        self.assertEqual(duration_seconds("8.5h"), 30600)
        self.assertEqual(duration_seconds("1.5m"), 90)
        for value in ("-2h", "0s", "nan", "1", "1hour", "9h2m"):
            with self.assertRaises(ValueError):
                duration_seconds(value)
        for mode in ("train", "collect", "mixed"):
            self.assertIsNone(Limits.resolve(cfg, mode, None, None, 1).count)
        self.assertEqual(Limits.resolve(cfg, None, None, None, None).count, cfg.steps)
        self.assertEqual(Limits.resolve(cfg, "collect", None, None, None).count, cfg.games_per_round)
        for incompatible in (("collect", 1, None), ("train", None, 1), ("mixed", None, 1), ("mixed", 0, None)):
            with self.assertRaises(ValueError):
                Limits.resolve(cfg, *incompatible, 30)
        for now, completed, reason in ((29, 2, "完成目标数量"), (30, 1, "达到运行时长")):
            budget = Budget(Limits("mixed", 2, 20), 5, 10, lambda: now)
            budget.completed = completed
            self.assertTrue(budget.finished())
            budget.request_stop("其他")
            self.assertEqual(budget.reason, reason)

    async def test_stop_during_refill_finishes_only_current_page(self):
        stop = asyncio.Event()
        store = Mock()
        store.pages.return_value = iter([[{"game_id": 3}], [{"game_id": 2}]])

        async def request(command, **options):
            if command == "status":
                return {"ok": True, "result": {"pools": [{"board_size": 9, "window_count": 0}]}}
            self.assertEqual(options["games"], [{"game_id": 3}])
            stop.set()
            return {
                "ok": True,
                "result": {"accepted": [3], "duplicates": [], "rejected": [],
                           "pools": [{"board_size": 9, "window_count": 2}]},
            }

        pools = await refill_from_database(Mock(request=request), store, small(), stop)
        self.assertEqual(pools[9]["window_count"], 2)

    async def test_dirty_deadline_during_collection_and_timeout_in_save(self):
        clock = [0.0]
        budget = Budget(Limits("mixed", None, 15), 10, 0, lambda: clock[0])
        # 先进入采棋，再让周期到期，写入期间达到本次任务时限。
        self.assertIsNone(budget.saving_in(False))
        self.assertEqual(budget.saving_in(True), 10)
        clock[0] = 10
        done = asyncio.Event()

        async def request(command, **kwargs):
            if command == "selfplay":
                await done.wait()
                return {"ok": False, "error": {"code": "interrupted"}}
            self.assertEqual(command, "stop_task")
            done.set()
            return {"ok": True, "result": {}}

        async def save(**kwargs):
            await asyncio.sleep(0)
            clock[0] += 6
            self.assertTrue(budget.finished())
            saves.current.model_version = "b"

        saves = Mock(engine=Mock(request=request), save=AsyncMock(side_effect=save))
        saves.current.model_version = "a"
        tasks = Tasks(saves, budget, RunSummary(step=5), Mock(), Mock(), Mock())
        tasks.version = "b"
        reply = await asyncio.wait_for(tasks._business("selfplay", Mock()), 2)
        self.assertEqual(reply["error"]["code"], "interrupted")
        await tasks.periodic()
        saves.save.assert_awaited_once_with(quit=False, expected_step=5, expected_version="b", progress=None)
        self.assertEqual(budget.saving_in(True), 10)

    async def test_untrusted_step_and_failed_publication_do_not_advance_pointer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = small()
            name = f"checkpoints/state-000002-{'2' * 32}.pt"
            (root / name).parent.mkdir()
            (root / name).touch()
            data = dict(
                path=name,
                model_step=2,
                model_version="a" * 32,
                snapshot_id="b" * 32,
                game_id=1,
                round_id=0,
                remaining=0,
                **cfg.identity,
            )
            engine = Mock(request=AsyncMock(return_value={"ok": True, "result": data}))
            saves = Saves(root, cfg, engine, None, True)
            with self.assertRaisesRegex(RuntimeError, "拒绝发布"):
                await saves.save(expected_step=1)
            self.assertFalse((root / "checkpoints/latest.json").exists())
            with self.assertRaisesRegex(RuntimeError, "水位"):
                await Saves(root, cfg, engine, None, True).save(expected_step=2, progress={"game_id": 2})
            self.assertFalse((root / "checkpoints/latest.json").exists())
            engine.request.reset_mock()
            saves = Saves(root, cfg, engine, None, True)
            with (
                patch("xiaqi.checkpoints.asyncio.sleep", new_callable=AsyncMock),
                patch("xiaqi.checkpoints.publish", side_effect=[OSError("busy"), None]) as publish,
            ):
                await saves.save(quit=True, expected_step=2)
                self.assertEqual(publish.call_count, 2)
            engine.request.assert_awaited_once_with("save_and_quit")
            self.assertEqual(saves.current, Snapshot(**data))
