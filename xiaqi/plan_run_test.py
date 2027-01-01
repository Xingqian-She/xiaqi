"""用短局、真实引擎、独立数据库和前台终端验证计划的跨进程接续。"""

import asyncio
import os
from pathlib import Path
from unittest.mock import patch

from .database import open_database
from .experiment import locked_experiment
from .run import run_experiment
from .run_test import ExperimentCase, foreground
from .tasks import Tasks
from .throughput import measurements
from .viewer.archive import Archive

DEMO = Path("xiaqi/configs/plan_demo.toml")


def collect(size, games=2):
    return f'[[plan]]\nkind = "collect"\nboard_size = {size}\nmin_games = {games}\n'


def train(*sizes, steps=2, windows=4):
    batches = ", ".join(
        f'{{ board_size = {n}, batch_size = {windows}, mini_batch_size = 2 }}' for n in sizes
    )
    return f'[[plan]]\nkind = "train"\nsteps = {steps}\nbatches = [{batches}]\n'


class PlanRunTest(ExperimentCase):
    def setup_plan(self, *stages, replace=()):
        text = DEMO.read_text()
        if stages:
            text = text.split("[[plan]]")[0] + "\n".join(stages)
        for old, new in replace:
            self.assertIn(old, text)
            text = text.replace(old, new)
        cfg = self.runs / "plan.toml"
        cfg.write_text(text)
        self.run_cli("new", "go", "--config", str(cfg), "--init-only")

    def interrupt(self, *, task=None):
        if task:
            pause = dict(XIAQI_TEST_PAUSE_TASK=str(task), XIAQI_TEST_PAUSE_GAMES="1")
            marker = "inference_started 1"
        else:
            pause = dict(XIAQI_TEST_PAUSE_STEP="1")
            marker = "backward_started 1"
        env = {**self.env, **pause, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"]}
        with foreground([*self.cli, "resume", "go", "--steps", "2"], env) as (proc, fd, wait):
            wait(marker)
            os.write(fd, b"\x03")
            wait("前台 Ctrl+C")
            self.assertEqual(proc.wait(timeout=35), 0)

    def collections(self):
        return [(r["model_step"], r["board_size"], r["committed"])
                for r in self.last_run() if r["kind"] == "collection"]

    def test_throughput_uses_complete_collections_and_adjacent_training_boundaries(self):
        self.run_cli("new", "go", "--config", "xiaqi/configs/small.toml", "--mode", "mixed", "--steps", "4")
        events = self.last_run()
        reports = list(measurements(events))
        batches = [r for r in reports if r["kind"] == "collection"]
        first, = [r for r in reports if r["kind"] == "first_update"]
        cycle, = [r for r in reports if r["kind"] == "cycle"]
        updates = [r["monotonic"] for r in events if r["kind"] == "plan_update"]
        self.assertEqual(first["seconds"], updates[0] - events[0]["monotonic"])
        self.assertEqual(cycle["seconds"], updates[3] - updates[1])
        self.assertEqual(cycle["updates"], 2)
        self.assertEqual((cycle["save_requests"], cycle["export_requests"]), (0, 0))
        self.assertTrue(batches)
        for batch in batches:
            self.assertEqual(batch["status"], "complete")
            self.assertEqual(batch["moves"], batch["qualified_moves"])
            self.assertEqual(batch["moves"] * 4, batch["root_backups"])
            self.assertEqual(batch["backups_per_move"], 4)
            self.assertEqual(batch["resignations"], 0)
            self.assertFalse(batch["profile_search"])
            self.assertGreater(batch["slots"], 0)
            self.assertLessEqual(0, batch["drain_seconds"])
            self.assertLessEqual(batch["drain_seconds"], batch["seconds"])
        older = [dict(kind="start", run_id="old"), dict(kind="finish", run_id="old")]
        self.assertEqual(list(measurements(older + events)),
                         [dict(kind="unavailable", run_id="old", reason="missing_monotonic"), *reports])
        receipt = next(r for r in events if r["kind"] == "collection")
        graph = receipt["graph"]
        graph["fallback_reason"] = "not_cuda"
        self.assertEqual(next(measurements(events))["status"], "fallback")
        graph["fallback_reason"] = ""
        receipt["simulations"] += 1
        with self.assertRaisesRegex(ValueError, "回传"):
            list(measurements(events))

    def test_joint_stop_after_backward_then_finish_and_cross_boundary(self):
        self.setup_plan()
        initial = self.snapshot.model_version
        self.interrupt()
        log = self.last_run()
        self.assertEqual(self.collections(), [(0, 9, 2), (0, 9, 2), (0, 19, 2)])
        self.assertEqual({e["model_version"] for e in log if e["kind"] == "committed"}, {initial})
        event, = [e for e in log if e.get("event") == "train_metrics"]
        self.assertEqual([(b["board_size"], b["batch_size"], b["unroll"], b["min_policy_visits"])
                          for b in event["batches"]], [(9, 4, 2, 1), (19, 4, 0, 8)])
        self.assertEqual(log[-1]["games_by_size"], {"9": 4, "19": 2})
        self.assertEqual(log[-1]["windows_by_size"], {"9": 4, "19": 4})
        self.assertEqual((self.snapshot.plan_steps, self.snapshot.model_step), (1, 1))
        self.assertIn("第 2/2 步", self.run_cli("doctor", "go", "--verify"))
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [])
        self.assertEqual(self.snapshot.plan_steps, 2)
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(2, 9, 2), (2, 9, 2), (2, 19, 2)])
        self.assertEqual(self.snapshot.plan_steps, 3)
        self.assertIn("第 2 轮第 3 阶段", self.last_run()[-1]["pending"])

    def test_repeated_same_size_independent_collect_and_resume_missing_only(self):
        self.setup_plan(collect(9), collect(9), train(9))
        self.interrupt(task=2)
        self.assertEqual(self.collections(), [(0, 9, 2), (0, 9, 1)])
        original = self.snapshot
        self.run_cli("resume", "go", "--mode", "collect", "--games", "1")
        self.assertEqual(self.snapshot, original)
        self.run_cli("resume", "go", "--mode", "collect", "--games", "2", "--board-size", "19")
        self.assertEqual(self.collections(), [(0, 19, 2)])
        item = Archive(self.root).rounds()[0]
        self.assertEqual((item["board_size"], item["budget_mode"], item["slow_budget"]), (19, "mixed", 8))
        self.assertEqual(self.snapshot, original)
        self.assertIn("第 2 阶段 9 路已采 1 盘", self.run_cli("doctor", "go", "--verify"))
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(0, 9, 1)])
        self.assertEqual(self.snapshot.plan_steps, 1)
        self.assertEqual(len({r["game_id"] for r in self.rows()}), 7)

    def rows(self):
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            return [row for page in store.pages(10) for row in page]

    def test_minimum_met_during_second_batch_does_not_drop_last_opening(self):
        self.setup_plan()
        self.interrupt(task=2)
        self.assertIn("第 2 批待补 1 盘", self.run_cli("doctor", "go", "--verify"))
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(0, 9, 1), (0, 19, 2)])

    def test_split_cycles_and_switching_to_extra_training(self):
        self.setup_plan(collect(9), train(9), collect(13), train(13),
                        replace=[('by_size."19"', 'by_size."13"'), ("board_size = 19", "board_size = 13")])
        self.run_cli("resume", "go", "--steps", "5")
        self.assertEqual(self.collections(), [(0, 9, 2), (2, 13, 2), (4, 9, 2)])
        self.run_cli("resume", "go", "--mode", "train", "--steps", "3")
        updates = [r for r in self.last_run() if r["kind"] == "plan_update"]
        self.assertEqual([(r["batches"][0]["board_size"], r["advance"]) for r in updates],
                         [(9, True), (13, False), (13, False)])
        self.assertEqual((self.snapshot.model_step, self.snapshot.plan_steps), (8, 6))
        self.run_cli("resume", "go", "--steps", "2")
        self.assertEqual(self.collections(), [(8, 13, 2)])
        self.assertEqual((self.snapshot.model_step, self.snapshot.plan_steps), (10, 8))

    def test_extra_updates_restart_whole_collection_group_only_after_changing_weights(self):
        self.setup_plan(collect(9), collect(19), train(9, 19))
        self.interrupt(task=2)
        original = self.snapshot
        args = ("resume", "go", "--mode", "train", "--steps", "1")
        self.assertIn("19 路开训还缺 2 个起点", self.run_cli(*args, ok=False))
        self.assertEqual(self.snapshot, original)
        self.assertIn("19 路已采 1 盘", self.run_cli("doctor", "go", "--verify"))
        self.run_cli("resume", "go", "--mode", "collect", "--board-size", "19", "--games", "1")
        self.run_cli(*args)
        self.assertEqual((self.snapshot.model_step, self.snapshot.plan_steps), (1, 0))
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(1, 9, 2), (1, 19, 2)])
        self.assertEqual(self.snapshot.plan_steps, 1)
        self.assertEqual(len(self.rows()), 8)

    def test_train_first_only_refills_short_pool_and_finishes_assigned_batch(self):
        self.setup_plan(train(9, 19, steps=1, windows=2), collect(9),
                        replace=[("min_train_windows = 4", "min_train_windows = 2")])
        error = self.run_cli("resume", "go", "--mode", "train", "--steps", "1", ok=False)
        self.assertIn("9 路开训还缺 2", error)
        self.assertIn("19 路开训还缺 2", error)
        self.assertEqual(self.collections(), [])
        self.run_cli("resume", "go", "--mode", "collect", "--games", "1")
        self.interrupt(task=1)
        self.assertEqual(self.collections(), [(0, 19, 1)])
        # 已经有两个 19 路起点，仍须补齐分配出去的第二盘。
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(0, 19, 1)])
        self.assertIn("第 1 轮第 2 阶段", self.last_run()[-1]["pending"])
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.collections(), [(1, 9, 2)])
        self.assertEqual(self.snapshot.plan_steps, 2)

    def test_unpublished_branch_games_are_imported_but_not_credited_at_same_step(self):
        self.setup_plan(collect(9), train(9, steps=1), collect(19), train(19, steps=1))
        initial = self.snapshot
        collect_task = Tasks.collect

        async def interrupt_after_commit(tasks, store, turn):
            games = await collect_task(tasks, store, turn)
            if turn.step == 1:
                tasks.engine._process.kill()
                await tasks.engine._process.wait()
            return games

        with (patch.object(Tasks, "collect", interrupt_after_commit),
              self.assertRaisesRegex(RuntimeError, "业务失败：引擎输出已关闭.*收尾失败：save_and_quit")):
            asyncio.run(run_experiment("go", new=False, runs=self.runs, steps=2, show_games=0))
        self.assertEqual(self.snapshot, initial)
        failed = self.last_run()
        self.assertIn("doctor go --verify", failed[-1]["pending"])
        old = [e for e in failed if e["kind"] == "committed" and e["board_size"] == 19]
        self.assertEqual(len(old), 2)
        self.run_cli("resume", "go", "--steps", "2")
        self.assertEqual(self.collections(), [(1, 19, 2)])
        log = self.last_run()
        changed = [e for e in log if e["kind"] == "committed"]
        self.assertNotEqual(changed[0]["model_version"], old[0]["model_version"])
        imports = [e["game_ids"] for e in log if e.get("command") == "add_games"]
        self.assertEqual(set(imports[0]), {e["game_id"] for e in old})
        self.assertEqual(len(self.rows()), 6)
        self.assertEqual((self.snapshot.model_step, self.snapshot.plan_steps), (2, 2))

    def test_no_progress_in_refill_stops_without_reducing_batch(self):
        self.setup_plan(train(9), replace=[("resign_enabled = false", "resign_enabled = true\n"
                         "resign_threshold = 1.0\nresign_turns = 1\nresign_disable_probability = 0.0")])
        error = self.run_cli("resume", "go", "--steps", "1", ok=False)
        self.assertIn("补采整批未产生可抽起点", error)
        self.assertEqual(self.collections(), [(0, 9, 2)])
        self.assertEqual(self.snapshot.model_step, 0)

    def test_invalid_later_train_stage_fails_before_install(self):
        for bad, reason in ((train(19, windows=10), "batch_size exceeds target_windows"),
                            (train(19, 19), "duplicate training board_size"),
                            (train(19, windows=3), "mini_batch_size must divide")):
            cfg = self.runs / "bad.toml"
            cfg.write_text(DEMO.read_text() + bad)
            error = self.run_cli("new", "go", "--config", str(cfg), "--init-only", ok=False)
            self.assertIn(reason, error)
            self.assertFalse((self.root / "config.toml").exists())
            self.assertFalse((self.root / "postgresql").exists())
