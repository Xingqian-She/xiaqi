"""核对计时口径、联合验收测速与评估入口。"""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

import tomllib

from .benchmark import benchmark as benchmark_games
from .benchmark import cache_report, measured_config, sample_counts, shadow_misses
from .database.fixtures import TWO_PASSES
from .evaluate import evaluate
from .experiment.checkpoints import latest
from .experiment.files import read_config
from .match import match
from .search_benchmark import benchmark as benchmark_roots
from .test_support import ExperimentCase
from .throughput import measurements


class BenchmarkTest(ExperimentCase):
    def test_bad_inputs_leave_no_identity_and_same_name_can_be_retried(self):
        config = Path("xiaqi/configs/small.toml")
        prior = self.runs / "measured.toml"
        prior.write_bytes(config.read_bytes() + b"\n[benchmark]\ngames = 2\n")
        prefixes = self.runs / "roots.json"

        def check_empty():
            self.assertEqual([p.name for p in self.root.iterdir()], [".writer.lock"])

        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            with self.assertRaisesRegex(ValueError, "已有计时报告"):
                asyncio.run(benchmark_games("go", prior, groups=1, updates=1))
            check_empty()
            with self.assertRaises(FileNotFoundError):
                asyncio.run(benchmark_roots("go", config, prefixes, repeats=1))
            check_empty()
            for bad in ("{", "{}", "[[]]", "[[],0]", "[[true],[]]", "[[-1],[]]", "[[3.5],[]]"):
                prefixes.write_text(bad)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    asyncio.run(benchmark_roots("go", config, prefixes, repeats=1))
                check_empty()
            prefixes.write_text("[[0],[1]]")
            asyncio.run(benchmark_roots("go", config, prefixes, repeats=1))
        self.assertEqual(self.snapshot.model_step, 0)
        self.assertEqual((self.root / "config.toml").read_bytes(), config.read_bytes())

    def test_encoder_trace_pins_each_root_and_separates_hands_and_games(self):
        # 容量三行时，读 3 要淘汰一个边界。FIFO 淘汰 1，LRU 淘汰 2，根 0 必须保留。
        traces = [[-1, 0, 1, 2, 1, 3, 1, 0, -1, 1, 0]]
        self.assertEqual(shadow_misses(traces, 0, False, False), 9)
        self.assertEqual(shadow_misses(traces, 3, False, False), 7)
        self.assertEqual(shadow_misses(traces, 3, False, True), 6)
        self.assertEqual(shadow_misses(traces, 3, True, False), 5)
        self.assertEqual(shadow_misses(traces, 3, True, True), 4)
        report = cache_report(traces * 2, slots=32, row_bytes=82 * 512 * 4)
        self.assertEqual((report["requests"], report["root_only"]), (18, 16))
        self.assertEqual((report["unique_per_hand"], report["unique_per_game"]), (12, 8))
        self.assertEqual(report["sweep"][-1]["misses"], 8)
        self.assertEqual(report["max_unique_per_hand"], 4)

    def test_encoder_sweep_includes_large_per_game_budgets_and_keeps_the_root(self):
        # 末尾再次读取最早的边界与真实根。容量不足时只需重算被淘汰的边界。
        trace = [-1, *range(150), 1, 0]
        report = cache_report([trace], slots=32, row_bytes=82 * 512 * 4)
        self.assertEqual(report["max_unique_per_hand"], 150)
        fifo = {r["mib"]: (r["rows_per_game"], r["misses"]) for r in report["sweep"]
                if not r["across"] and not r["lru"]}
        self.assertEqual(fifo[256], (49, 151))
        self.assertEqual(fifo[512], (99, 151))
        self.assertEqual(fifo[1024], (199, 150))
        self.assertEqual(fifo[2048], (399, 150))

    def test_label_rates_count_overlapping_windows_including_terminal_values(self):
        game = dict(moves=[{"total": n} for n in (600, 100, 600, 100)])
        resign = dict(moves=[{"total": 100}])
        self.assertEqual(sample_counts([game, resign], 600, 5),
                         dict(visits=1500, qualified_moves=2, policy_labels=4, value_labels=16))

    def test_benchmark_reserves_real_serials_and_trains_outside_the_plan(self):
        # 隔离采集序号的随机流。只用噪声给根边分配先验，避免模型恰好总选同一条路径。
        config = Path(self.config({"fixed_budget = 4": "fixed_budget = 4\nroot_noise_fraction = 1.0"}))
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            asyncio.run(benchmark_games("go", config, groups=1, updates=0))
            self.run_cli("resume", "go", "--mode", "collect", "--games", "2")
            rows = self.rows()
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({g["record_text"] for g in rows}), 4)
            events = [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["collection_id"] for r in events if r["kind"] == "committed"], [1, 1, 2, 2])
            skipped, collected = measurements(events)
            self.assertEqual((skipped["reason"], collected["kind"]), ("benchmark", "collection"))
            self.assertEqual((collected["run_id"], collected["committed"]), (events[-1]["run_id"], 2))
            legacy = [r for r in events if r["kind"] != "benchmark_start"]
            self.assertEqual(list(measurements(legacy)), [skipped, collected])
            measured, = [r for r in events if r["kind"] == "timed_games"]
            self.assertEqual(measured["last_four_seconds"], measured["seconds"])
            self.assertTrue(0 <= measured["last_game_seconds"] <= measured["seconds"])
            self.assertEqual(measured["qualified_moves"], measured["windows"])
            self.assertEqual(measured["qualified_moves_per_second"], measured["windows_per_second"])
            asyncio.run(benchmark_games("updated", config, groups=1, updates=2))
            root = self.runs / "updated"
            saved = latest(root, read_config(root, new=False))
            self.assertEqual((saved.game_id, saved.model_step, saved.plan_steps), (2, 2, 0))
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["model_step"] for r in events if r["kind"] == "after_update_probe"], [2])

    def test_benchmark_stops_when_refill_makes_no_progress(self):
        source = Path(self.config({"komi = 7.0": "komi = 82", "max_moves = 6": """max_moves = 1
resign_enabled = true
resign_threshold = -0.95
resign_turns = 1
resign_disable_probability = 0.0"""}))
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            with self.assertRaisesRegex(RuntimeError, "未产生可抽起点"):
                asyncio.run(asyncio.wait_for(benchmark_games("go", source, groups=1, updates=1), 25))
        self.assertEqual([g["move_count"] for g in self.rows()], [0, 0])
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            asyncio.run(benchmark_games("collect_zero", source, groups=1, updates=0))
            summary = tomllib.loads((self.runs / "collect_zero/measured.toml").read_text())["benchmark"]
            self.assertEqual((summary["games"], summary["windows_per_second"]), (2, 0))

    def test_untracked_benchmark_cannot_resume_collection_on_an_unknown_stream(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        (self.root / "measured.toml").write_text("[benchmark]\ngames = 2\n")
        before, saved = self.rows(), self.snapshot
        output = self.run_cli("resume", "go", "--mode", "collect", "--games", "1", ok=False)
        self.assertIn("缺少 collection_id", output)
        self.assertEqual(self.rows(), before)
        self.assertEqual(self.snapshot, saved)

    def test_benchmarks_and_paired_evaluation_use_immutable_independent_experiments(self):
        config = Path("xiaqi/configs/small.toml")
        # 两个实验最终手数上限都是 6。左方还覆盖默认尺寸的预算、并发盘数和缓存追踪。
        left = Path(self.config({"max_moves = 6": """max_moves = 10
[selfplay.by_size."9"]
max_moves = 6
parallel_games = 1
budget_mode = "mixed"
fast_budget = 2
slow_budget = 4
trace_encoder = true"""}))
        self.create()
        self.seed(TWO_PASSES)
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            asyncio.run(benchmark_games("left", left, groups=1, updates=0))
            measured = tomllib.loads((self.runs / "left/measured.toml").read_text())["benchmark"]
            self.assertEqual((measured["budget_mode"], measured["games"]), ("mixed", 1))
            asyncio.run(benchmark_roots("right", config, prefixes=None, repeats=1))
            rows = [json.loads(line) for line in (self.runs / "right/events.jsonl").read_text().splitlines()]
            skipped, = measurements(rows)
            self.assertEqual(skipped["reason"], "benchmark")
            probe, = [e for e in rows if e["kind"] == "probe"]
            summary, = [e for e in rows if e["kind"] == "probe_summary"]
            self.assertEqual(summary["repetitions"], [probe["seconds"]])
            self.assertAlmostEqual(probe["seconds"] - probe["wall_seconds"], probe["clock_delta_seconds"])
            before = (self.runs / "left/checkpoints/latest.json").read_bytes()
            report = asyncio.run(evaluate("left", "go", games=1))
            self.assertEqual((report["step"], report["roots"]), (0, 2))
            self.assertTrue(0 <= report["value_brier"] <= 1)
            paired = asyncio.run(match("left", "right", "go", pairs=1, plies=1, budget=2))
            self.assertEqual(paired["games"][0]["moves"], paired["games"][1]["moves"])
            self.assertEqual((paired["win_half"], paired["mean_margin"]), (.5, 0.))
            self.assertEqual((self.runs / "left/checkpoints/latest.json").read_bytes(), before)
            for name, source in (("left", left), ("right", config)):
                self.assertEqual((self.runs / name / "config.toml").read_bytes(), source.read_bytes())
            with self.assertRaises(ValueError):
                asyncio.run(benchmark_roots("left", config, prefixes=None, repeats=1))

    def test_measured_config_preserves_the_exact_search_and_training_settings(self):
        for filename in ("small.toml", "first_train.toml"):
            source = (Path("xiaqi/configs") / filename).read_text()
            original = tomllib.loads(source)
            mode = original["selfplay"].get("budget_mode", "fixed")
            timing = {"budget_mode": mode, "games": 32}
            selected = tomllib.loads(measured_config(source, timing, budget_mode=mode))
            self.assertEqual(selected.pop("benchmark"), timing)
            self.assertEqual(selected, original)
            with self.assertRaises(ValueError):
                measured_config(source, {"budget_mode": "other"}, budget_mode=mode)
