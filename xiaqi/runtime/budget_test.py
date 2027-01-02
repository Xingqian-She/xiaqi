"""调度时钟、故障边界和不依赖真实耗时的停止测试。"""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from ..events import Elapsed
from ..experiment.checkpoints import ModelState, Saves, Snapshot
from ..experiment.config import parse_config
from .budget import Budget, Limits, duration_seconds
from .control import RunControl, RunSummary
from .refill import refill_from_database


def small():
    return parse_config(Path("xiaqi/configs/small.toml").read_bytes(), "1" * 32)


class ScheduleTest(unittest.IsolatedAsyncioTestCase):
    def test_elapsed_compares_the_same_interval_and_keeps_monotonic_seconds(self):
        for seconds, wall, alert in (
            (30, 30, False), (30, 25, False), (30, 24, True), (30, 36, True),
            (1, -1, True), (12000, 11988, False), (12000, 11987, True),
        ):
            with (self.subTest(seconds=seconds, wall=wall),
                  patch("xiaqi.events.monotonic", side_effect=[50, 50 + seconds]),
                  patch("xiaqi.events.time", side_effect=[1000, 1000 + wall]),
                  patch("xiaqi.events.warn") as warn):
                self.assertEqual(Elapsed().measure("本次运行"), dict(
                    seconds=seconds, wall_seconds=wall, clock_delta_seconds=seconds - wall))
                self.assertEqual(warn.call_count, int(alert))

    def test_wall_clock_failure_does_not_change_the_deadline_or_next_sample(self):
        with (patch("xiaqi.events.monotonic", side_effect=[10, 25, 25, 26, 26, 36]),
              patch("xiaqi.events.time", side_effect=[100, OSError(), float("nan"), 500, 510, 520]),
              patch("xiaqi.events.warn") as warn):
            first = Elapsed()
            budget = Budget(Limits("mixed", None, 15), 60, first.started, lambda: 25)
            self.assertEqual(first.measure("采棋"), {"seconds": 15})
            self.assertTrue(budget.finished())
            self.assertEqual(budget.reason, "达到运行时长")
            self.assertEqual(Elapsed().measure("采棋"), {"seconds": 1})
            self.assertEqual(Elapsed().measure("采棋")["clock_delta_seconds"], 0)
            self.assertEqual(warn.call_count, 2)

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
        self.assertEqual(Limits.resolve(cfg, "collect", None, None, None).count, cfg.games_per_task)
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

        async def save(expected):
            await asyncio.sleep(0)
            clock[0] += 6
            self.assertTrue(budget.finished())
            saves.current.state = expected

        saves = Mock(engine=Mock(request=request), save=AsyncMock(side_effect=save))
        saves.current.state = ModelState(4, "a", 12, 3)
        model = ModelState(5, "b", 14, 4)
        control = RunControl(small(), saves.engine, saves, budget, RunSummary(model=model), Mock(), Mock())
        reply = await asyncio.wait_for(control.execute("selfplay", Mock()), 2)
        self.assertEqual(reply["error"]["code"], "interrupted")
        await control.periodic()
        saves.save.assert_awaited_once_with(model)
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
                plan_steps=0,
                **cfg.identity,
            )
            engine = Mock(request=AsyncMock(return_value={"ok": True, "result": data}))
            saves = Saves(root, cfg, engine, None, True)
            with self.assertRaisesRegex(RuntimeError, "拒绝发布"):
                await saves.save(ModelState(1, "a" * 32, 1, 0))
            self.assertFalse((root / "checkpoints/latest.json").exists())
            with self.assertRaisesRegex(RuntimeError, "水位"):
                await Saves(root, cfg, engine, None, True).save(ModelState(2, "a" * 32, 2, 0))
            self.assertFalse((root / "checkpoints/latest.json").exists())
            engine.request.reset_mock()
            saves = Saves(root, cfg, engine, None, True)
            with (
                patch("xiaqi.experiment.checkpoints.asyncio.sleep", new_callable=AsyncMock),
                patch("xiaqi.experiment.checkpoints.publish", side_effect=[OSError("busy"), None]) as publish,
            ):
                await saves.save(Snapshot(**data).state, quit=True)
                self.assertEqual(publish.call_count, 2)
            engine.request.assert_awaited_once_with("save_and_quit")
            self.assertEqual(saves.current, Snapshot(**data))
