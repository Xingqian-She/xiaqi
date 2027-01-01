"""真实模型、PostgreSQL、前台终端与生产调度入口的集成验收。"""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import psycopg
import tomllib

from .benchmark import benchmark as benchmark_games
from .benchmark import cache_report, measured_config, sample_counts, shadow_misses
from .checkpoints import latest
from .collection import GameDelivery
from .throughput import measurements
from .database import GameStore, Round, open_database
from .database.store_test import TWO_PASSES
from .engine_client import open_engine
from .engine_client import result as _result
from .evaluate import evaluate
from .experiment import locked_experiment, read_config
from .match import match
from .resignation import Decision
from .search_benchmark import benchmark as benchmark_roots
from .pool import refill_from_database
from .run import run_experiment
from .run_test import ExperimentCase, foreground
from .viewer.archive import Archive


class CollectionTest(ExperimentCase):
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

    def config(self, replacements):
        text = Path("xiaqi/configs/small.toml").read_text()
        for old, new in replacements.items():
            self.assertIn(old, text)
            text = text.replace(old, new)
        path = self.runs / "settings.toml"
        path.write_text(text)
        return str(path)

    def rows(self):
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            return [row for page in store.pages(10) for row in page]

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

    def test_invalid_engine_options_fail_before_creating_database(self):
        for old, bad in (("fixed_budget = 4","fixed_budgte = 4"), ("target_windows = 8", "target_windows = 3"),
                         ("max_depth = 3", "max_depth = 3\nencoder_cache_bytes = -1"),
                         ("mini_batch_size = 2", "mini_batch_size = 3"),
                         ("max_depth = 3", "max_depth = 3\ntemperature_end = 1.1"),
                         ("max_depth = 3", "max_depth = 3\nsegment_length = 0")):
            cfg = self.config({old: bad})
            self.run_cli("new", "go", "--config", cfg, "--init-only", ok=False)
            self.assertFalse((self.root/"postgresql").exists())
            self.assertFalse((self.root/"config.toml").exists())

    def test_inactive_size_fails_preflight_and_default_size_drives_archive(self):
        cfg = self.config({"[pool]": """[selfplay.by_size."9"]
max_moves = 2
budget_mode = "mixed"
fast_budget = 2
slow_budget = 8
slow_probability = 1.0
[selfplay.by_size."19"]
segment_length = 0
[[pools]]
board_size = 19
target_windows = 8
min_train_windows = 4
[[pools]]
board_size = 9"""})
        report = self.run_cli("new", "go", "--config", cfg, "--init-only", ok=False)
        self.assertIn("board_size=19", report)
        self.assertIn("segment_length", report)
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            with self.assertRaisesRegex(ValueError, "引擎配置无效"):
                asyncio.run(benchmark_games("go", Path(cfg), groups=1, updates=0))
            with self.assertRaisesRegex(ValueError, "引擎配置无效"):
                asyncio.run(benchmark_roots("go", Path(cfg), prefixes=None, repeats=1))
        self.assertFalse((self.root / "postgresql").exists())
        self.assertFalse((self.root / "config.toml").exists())
        path = Path(cfg)
        path.write_text(path.read_text().replace("segment_length = 0", "segment_length = 1"))
        self.run_cli("new", "go", "--config", cfg, "--mode", "collect", "--games", "2")
        self.assertEqual([(g["board_size"], g["max_moves"]) for g in self.rows()], [(9, 2), (9, 2)])
        item, = Archive(self.root).rounds()
        self.assertEqual((item["budget_mode"], item["slow_budget"]), ("mixed", 8))

    def test_invalid_board_size_fails_before_install(self):
        for bad in ("7", "10", "21", "9.0", "true"):
            with self.subTest(bad=bad):
                cfg = self.config({"board_size = 9": f"board_size = {bad}"})
                report = self.run_cli("new", "go", "--config", cfg, "--init-only", ok=False)
                self.assertIn("board_size", report)
                self.assertFalse((self.root / "postgresql").exists())
                self.assertFalse((self.root / "config.toml").exists())

    def test_wrong_board_or_version_is_not_committed_and_final_receipt_is_checked(self):
        store = Mock(spec=GameStore)
        expected = dict(model_step=0, board_size=9, model_version="v0")
        event = dict(request_id="s", event="game_finished", local_game_id="g1", model_version="v0",
                     game=dict(TWO_PASSES, model_step=0), opening_index=0, fast_moves=0, slow_moves=0)
        turn = Round(id=1, step=0, version="v1", target=1, selected=[], missing=[0], board_size=9, key=None, batch=1)
        with self.assertRaisesRegex(ValueError, "权重"):
            GameDelivery(store, 0, lambda *_: None, turn, 1, options=TWO_PASSES, version="v0")
        turn = Round(1, "v0", 0, 1, [], [0], 9, None, 1)
        for bad, field in ((dict(game=dict(event["game"], board_size=13)), "board_size"),
                           (dict(game=dict(event["game"], model_step=1)), "步数"),
                           (dict(game=dict(event["game"], board_size=9.)), "board_size"),
                           (dict(game=dict(event["game"], komi=0, black_result=0)), "komi"),
                           (dict(game=dict(event["game"], ko_rule="other")), "ko_rule"),
                           (dict(game=dict(event["game"], max_moves=7)), "max_moves"),
                           (dict(model_version="wrong"), "版本")):
            delivery = GameDelivery(store, 0, lambda *_: None, turn, 1, options=TWO_PASSES, version="v0")
            delivery.receive({**event, **bad})
            with self.assertRaisesRegex(RuntimeError, field):
                delivery.finish(dict(request_id="s", result=dict(expected, completed_games=1)))
        store.append_game.assert_not_called()
        delivery = GameDelivery(store, 0, lambda *_: None, turn, 1, options=TWO_PASSES, version="v0")
        with self.assertRaisesRegex(RuntimeError, "board_size"):
            delivery.finish(dict(request_id="s", result=dict(expected, board_size=13, completed_games=0)))

    def test_wrong_size_on_refill_stops_before_any_update(self):
        self.create()
        saved = self.snapshot
        valid = dict(TWO_PASSES, model_step=0)
        other = dict(valid, board_size=13, record_text="169 169:1\n169 169:1")
        self.seed(valid, valid, other)
        output = self.run_cli("resume", "go", "--mode", "train", "--steps", "1", ok=False)
        self.assertIn("board_size", output)
        self.assertFalse(any(r.get("command") == "train" for r in self.last_run()))
        self.assertEqual((self.snapshot.model_step, self.snapshot.model_version),
                         (saved.model_step, saved.model_version))

    def test_duplicate_finished_event_is_counted_and_never_committed_twice(self):
        store = Mock(spec=GameStore)
        store.append_game.return_value = 7
        records = []
        turn = Round(1, "v0", 0, 1, [], [0], 9, None, 1)
        delivery = GameDelivery(store, 0, lambda kind,data: records.append((kind,data)), turn, 1,
                                options=TWO_PASSES, version="v0")
        event = {"request_id":"s","event":"game_finished","local_game_id":"g1","model_version":"v0","opening_index":0,
                 "game":{**TWO_PASSES,"model_step":0},"fast_moves":0,"slow_moves":0}
        delivery.receive(event)
        delivery.receive(event)
        with self.assertRaisesRegex(RuntimeError, "重复"):
            delivery.finish({"request_id":"s","result":{"completed_games":2,"model_step":0,"board_size":9,"model_version":"v0"}})
        store.append_game.assert_called_once()
        self.assertEqual((records[-1][1]["received"],records[-1][1]["committed"]), (2,1))

    def test_auto_resign_checks_whole_round_before_commit_for_partial_delivery(self):
        turn = Round(7, "v0", 0, 10, [], [4, 8], 9, None, 1)
        store = Mock(spec=GameStore)
        delivery = GameDelivery(store, 0, lambda *_: None, turn, 3, options=TWO_PASSES, version="v0",
                                decision=Decision(-.95, [0, 8], [], 5))
        for index in (0, 1):
            game = dict(TWO_PASSES, model_step=0, move_count=0, end_reason="resignation", record_text="")
            delivery.receive(dict(request_id="s", event="game_finished", local_game_id=f"g{index}", model_version="v0",
                                  game=game, opening_index=index, fast_moves=0, slow_moves=0))
        store.append_game.assert_called_once_with(dict(game, round_id=7, collection_id=3, opening=8))
        self.assertIn("名单外认输", delivery.errors[0]["reason"])

    def test_resignation_is_committed_without_a_move_and_replays_as_resignation(self):
        cfg = self.config({"max_depth = 3": "max_depth = 3\nsegment_length = 2\nresign_enabled = true\n"
                           "resign_threshold = 1.0\nresign_turns = 1\nresign_disable_probability = 0.0"})
        self.run_cli("new", "go", "--config", cfg, "--mode", "collect", "--games", "2")
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        for game in rows:
            self.assertEqual((game["end_reason"], game["black_result"], game["move_count"], game["record_text"]),
                             ("resignation", -1, 0, ""))
        result = next(e for e in self.last_run() if e["kind"] == "collection")
        self.assertEqual((result["root_backups"], result["simulations"]), (8, 0))
        report, = measurements(self.last_run())
        self.assertEqual((report["resignations"], report["qualified_moves"]), (2, 0))
        self.assertIsNone(report["backups_per_move"])
        archive = Archive(self.root)
        item, = archive.rounds()
        self.assertEqual(item["resignation"]["natural"]["games"], 0)
        shown = archive.game(item["round_id"], item["games"][0]["game_id"])
        self.assertEqual(shown["players"], ["B"])
        self.assertIsNone(shown["turns"][0]["action"])
        self.assertEqual(shown["turns"][0]["root"]["count"], 4)

    def test_real_mixed_moves_pool_labels_and_new_weight_round(self):
        # 一手一盘，K=0，B 等于池容量；所有落子前起点各抽一次，可精确核对策略标签数。
        cfg = self.config({
            "max_depth = 3": 'max_depth = 1\nbudget_mode = "mixed"',
            "max_moves = 6": "max_moves = 1", "unroll = 2": "unroll = 0",
            "batch_size = 4": "batch_size = 16", "min_train_windows = 4": "min_train_windows = 16",
            "target_windows = 8": "target_windows = 16", "games_per_task = 2": "games_per_task = 8",
            "steps = 2": "steps = 1", 'mode = "train"': 'mode = "mixed"',
            "lr = 0.0002": "lr = 0.0002\nwarmup_steps = 30",
        })
        self.run_cli("new", "go", "--config", cfg, "--steps", "2")
        log = self.last_run()
        rounds = [r for r in log if r["kind"] == "collection"]
        self.assertEqual([(r["model_step"], r["committed"]) for r in rounds], [(0,8), (0,8), (1,8)])
        rows = sorted(self.rows(), key=lambda r: r["game_id"])
        budgets = [sum(int(v.split(":")[1]) for v in g["record_text"].split()[1:]) for g in rows]
        self.assertEqual(set(budgets), {100, 600})
        self.assertEqual([r["model_step"] for r in rows], [0]*16+[1]*8)
        for i, r in enumerate(rounds):
            moves = budgets[i*8:(i+1)*8]
            self.assertEqual((r["fast_moves"], r["slow_moves"]), (moves.count(100), moves.count(600)))
            self.assertEqual((r["simulations"], r["prepared_roots"]), (sum(moves), 8))
        metrics = [r for r in log if r.get("event") == "train_metrics"]
        self.assertEqual(len(metrics), 2)
        for i, metric in enumerate(metrics):
            self.assertAlmostEqual(metric["learning_rate"], .0002*(i+1)/30)
            heads = metric["heads"]
            self.assertEqual(heads["policy"]["full"]["count"], budgets[i*8:i*8+16].count(600))
            self.assertEqual(set(heads), {"policy", "value"})
            self.assertEqual(heads["value"]["full"]["count"], 16)
            self.assertAlmostEqual(metric["total_loss"], sum(h["full"]["mean"] for h in heads.values()))
        imported = [r["result"]["status"] for r in log if "accepted" in r.get("result", {})]
        self.assertEqual([(p["window_count"],p["ready"]) for p in imported], [(8,False),(16,True),(16,True)])
        self.run_cli("resume", "go", "--mode", "train", "--steps", "1")
        state = next(r["result"] for r in self.last_run() if "optimizer_location" in r.get("result", {}))
        self.assertEqual(state["min_policy_visits"], 600)
        self.assertAlmostEqual(next(r["learning_rate"] for r in self.last_run() if r.get("event") == "train_metrics"),
                               .0002*3/30)

    def test_mixed_cache_budget_and_timings_survive_two_training_transitions(self):
        out = self.run_cli("new", "go", "--config", "xiaqi/configs/small.toml", "--mode", "mixed", "--steps", "5")
        self.assertNotIn("本批将直接推理", out)
        records = self.last_run()
        groups = [r for r in records if r["kind"] == "collection"]
        self.assertEqual([r["model_step"] for r in groups], [0, 2, 4])
        for group in groups:
            first, *games = [r for r in records if r.get("request_id") == group["request_id"] and "event" in r]
            self.assertEqual(first["event"], "encoder_cache")
            self.assertEqual([g["event"] for g in games], ["game_finished"] * 2)
            cache = group["encoder_cache"]
            self.assertGreater(cache["hits"], 0)
            self.assertGreater(cache["peak_bytes"], 0)
            self.assertEqual(cache["limit_bytes"], first["encoder_cache"]["limit_bytes"])
            self.assertEqual(cache["requests"] - cache["hits"], group["forwards"]["encoder"]["samples"])
            self.assertAlmostEqual(group["games_per_second"] * group["seconds"], 2)
        for interval in [*groups, records[-1]]:
            self.assertAlmostEqual(interval["seconds"] - interval["wall_seconds"], interval["clock_delta_seconds"])
        self.assertEqual((self.snapshot.model_step, self.snapshot.plan_steps), (5, 5))

    def test_tiny_cache_warns_before_any_game_even_if_interrupted_and_can_resume(self):
        cfg = self.config({"parallel_games = 2": "parallel_games = 2\nencoder_cache_bytes = 1"})
        self.run_cli("new", "go", "--config", cfg, "--init-only")
        env = {**self.env, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"], "XIAQI_TEST_PAUSE_GAMES": "0"}
        args = ("resume", "go", "--mode", "mixed", "--steps", "1")
        with foreground([*self.cli, *args], env) as (proc, fd, wait):
            wait("本批将直接推理")
            os.write(fd, b"\x03")
            self.assertEqual(proc.wait(timeout=35), 0)
        empty, = [r for r in self.last_run() if r["kind"] == "collection"]
        warning, = [r for r in self.last_run() if r["kind"] == "encoder_cache_warning"]
        self.assertIn("每盘不足一行", warning["message"])
        self.assertEqual(warning["request_id"], empty["request_id"])
        # stop_task 在轮间生效，已进入 before_inference 的首轮仍会完成开局编码。
        self.assertEqual((empty["committed"], empty["completed_games"]), (0, 0))
        self.assertLessEqual(empty["batching"]["rounds"], 1)
        self.assertEqual(empty["encoder_cache"]["requests"], empty["started_games"])
        self.assertIn("wall_seconds", empty)
        out = self.run_cli(*args)
        self.assertEqual(out.count("本批将直接推理"), 1)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.snapshot.plan_steps, 1)
        health, = [r for r in self.last_run() if r["kind"] == "collection_health"]
        self.assertIn("每盘不足一行", health["warnings"][0])

    def test_intentionally_disabled_cache_is_silent(self):
        cfg = self.config({"parallel_games = 2": "parallel_games = 2\nencoder_cache_bytes = 0"})
        out = self.run_cli("new", "go", "--config", cfg, "--mode", "collect", "--games", "2")
        self.assertNotIn("本批将直接推理", out)
        self.assertFalse(any(r["kind"] == "encoder_cache_warning" for r in self.last_run()))
        health, = [r for r in self.last_run() if r["kind"] == "collection_health"]
        self.assertEqual((health["encoder_bytes"], health["warnings"]), (0, []))

    def test_cpu_reports_graph_fallback_and_still_commits_games(self):
        cfg = self.config({"cuda_graphs = false": "cuda_graphs = true"})
        out = self.run_cli("new", "go", "--config", cfg, "--mode", "collect", "--games", "2")
        events = self.last_run()
        report, = measurements(events)
        self.assertEqual((report["status"], report["fallback_reason"], report["committed"]), ("fallback", "not_cuda", 2))
        self.assertEqual(report["actual_cache"], "branch_a")
        health, = [r for r in events if r["kind"] == "collection_health"]
        warning, = health["warnings"]
        self.assertIn("CUDA Graph", warning)
        self.assertIn("CPU", warning)
        self.assertIn(warning, out)

    def test_collect_only_interrupt_drains_second_request_and_uses_no_training_resources(self):
        # 至少两手才能在下一盘的根批结束后仍有在途搜索。一手上限会在根批内直接按棋规完局。
        cfg = self.config({"parallel_games = 2": "parallel_games = 1", "max_moves = 6": "max_moves = 2"})
        self.run_cli("new", "go", "--config", cfg, "--init-only")
        env = {**self.env, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"],
               "XIAQI_TEST_PAUSE_TASK": "2", "XIAQI_TEST_PAUSE_GAMES": "1"}
        with foreground([*self.cli, "resume", "go", "--mode", "collect", "--games", "4"], env) as (proc, fd, wait):
            wait("inference_started 1")
            os.write(fd, b"\x03")
            self.assertEqual(proc.wait(timeout=35), 0)
        log = self.last_run()
        state = next(r["result"] for r in log if "optimizer_location" in r.get("result", {}))
        self.assertEqual((state["optimizer_location"],state["pool_allocated"]), ("weights_only",False))
        rounds = [r for r in log if r["kind"] == "collection"]
        self.assertEqual([(r["model_step"],r["received"],r["committed"]) for r in rounds], [(0,2,2),(0,1,1)])
        # 中断轮的已提交棋谱仍可回填，但不能当作完整轮发布或纳入试算。
        archive = Archive(self.root)
        self.assertEqual([item["round"] for item in archive.rounds()], [1])
        self.assertEqual([item["collected"] for item in archive.summaries()], [2])
        events = [r for r in log if r.get("event") == "game_finished"]
        self.assertEqual(len({r["local_game_id"] for r in events}), 3)
        self.assertEqual(len(self.rows()), 3)
        replies = [r for r in log if r["kind"] == "receive" and "ok" in r]
        self.assertEqual(replies[-3]["error"]["code"], "interrupted")
        self.assertEqual(replies[-3]["result"]["completed_games"], 1)
        self.assertEqual(replies[-1]["result"], {"model_step":0, "saved":False})
        self.assertFalse(any(r.get("command") == "add_games" for r in log))
        self.run_cli("resume", "go", "--mode", "collect", "--games", "1")
        seeds = [r for r in self.last_run() if r["kind"] == "collection_seed"]
        self.assertGreater(seeds[0]["collection_id"], max(r["collection_id"] for r in log if r["kind"]=="collection_seed"))
        self.assertEqual(len(self.rows()), 4)

    def test_stop_with_queued_replacement_resumes_only_uncommitted_openings(self):
        # 种子 42 的第一批先慢后快。允许深入搜索，避免慢盘在第一层反复回传同一叶。
        cfg = self.config({"games_per_task = 2": "games_per_task = 4", "max_moves = 6": "max_moves = 2",
                           "max_depth = 3": "max_depth = 0",
                           "fixed_budget = 4": 'budget_mode = "mixed"\nfast_budget = 1\nslow_budget = 32\nslow_probability = 0.5'})
        self.run_cli("new", "go", "--config", cfg, "--init-only")
        env = {**self.env, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"], "XIAQI_TEST_PAUSE_GAMES": "1"}
        args = ("resume", "go", "--mode", "mixed", "--steps", "1")
        with foreground([*self.cli, *args], env) as (proc, fd, wait):
            wait("inference_started 1")
            os.write(fd, b"\x03")
            self.assertEqual(proc.wait(timeout=35), 0)
        first_log = log = self.last_run()
        first, = [r for r in log if r["kind"] == "collection"]
        self.assertEqual((first["started_games"], first["committed"], first["batching"]["pending"]), (3, 1, 1))
        cache = first["encoder_cache"]
        self.assertEqual(cache["requests"] - cache["hits"], first["forwards"]["encoder"]["samples"] + 1)
        committed, = [r for r in log if r["kind"] == "committed"]
        self.assertEqual(committed["opening"], 1)
        self.assertEqual(len(self.rows()), 1)
        self.run_cli(*args)
        log = self.last_run()
        resumed, = [r for r in log if r["kind"] == "collection"]
        self.assertEqual((resumed["committed"], resumed["batching"]["pending"]), (3, 0))
        added = [r for r in log if r["kind"] == "committed"]
        self.assertEqual({r["round_id"] for r in added}, {committed["round_id"]})
        self.assertEqual(sorted(r["opening"] for r in added), [0, 2, 3])
        self.assertEqual(len(self.rows()), 4)
        self.assertEqual((self.snapshot.plan_steps, self.snapshot.model_step), (1, 1))

        for events in (first_log, log):
            item, = [r for r in measurements(events) if r["kind"] == "collection"]
            self.assertEqual(item["status"], "incomplete_or_other_size")

    def test_timed_parallel_cut_resumes_only_missing_openings_and_remaining_updates(self):
        cfg = self.config({"games_per_task = 2":"games_per_task = 4", "max_moves = 6":"max_moves = 2"})
        self.run_cli("new","go","--config",cfg,"--init-only")
        env = {**self.env, "XIAQI_ENGINE":os.environ["XIAQI_TEST_DRIVER"],"XIAQI_TEST_PAUSE_GAMES":"2"}
        with foreground([*self.cli,"resume","go","--mode","mixed","--duration","5s"],env) as (proc,_,wait):
            wait("inference_started 2")
            wait("达到运行时长")
            self.assertEqual(proc.wait(timeout=35),0)
        first = next(r for r in self.last_run() if r["kind"]=="collection")
        self.assertEqual((first["started_games"],first["completed_games"],first["committed"]),(4,2,2))
        self.assertEqual(len(self.rows()),2)
        self.assertFalse(Archive(self.root).summaries())
        self.run_cli("resume","go","--mode","mixed","--steps","1")
        second = next(r for r in self.last_run() if r["kind"]=="collection")
        self.assertEqual(second["committed"],2)
        self.assertEqual(len(self.rows()),4)
        self.assertEqual(self.snapshot.plan_steps,1)
        completed, = Archive(self.root).summaries()
        self.assertEqual(completed["collected"],4)
        self.assertEqual(completed["resignation"]["natural"]["games"],4)
        self.assertEqual(len(Archive(self.root).rounds()[0]["games"]),3)
        self.run_cli("resume","go","--mode","mixed","--steps","1")
        self.assertEqual(len(self.rows()),4)
        self.assertEqual((self.snapshot.plan_steps,self.snapshot.model_step),(2,2))

    def test_commit_then_kill_recovers_from_120_and_imports_the_121_game(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        self.run_cli("resume", "go", "--steps", "120")
        committed = []
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            cfg = read_config(exp.root, new=False)

            async def crash():
                async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
                    _result(await engine.request("load_checkpoint", path=self.snapshot.path))
                    await refill_from_database(engine, store, cfg)
                    self.assertEqual(_result(await engine.request("train", steps=1))["model_step"], 121)

                    def interrupt(event):
                        if not committed:
                            committed.append(store.append_game(event["game"]))
                            engine._process.kill()  # SIGKILL 同步点位于真实 COMMIT 与 add_games/save 之间。

                    await engine.request("selfplay", games=8, on_event=interrupt)

            with self.assertRaises(ConnectionError):
                asyncio.run(crash())
        self.assertEqual(self.snapshot.model_step, 120)
        row = self.rows()[0]
        self.assertEqual((row["game_id"],row["model_step"]), (committed[0],121))
        self.run_cli("resume", "go", "--mode", "train", "--steps", "1")
        log = self.last_run()
        self.assertEqual([r["model_step"] for r in log if r["kind"] == "loaded"], [120])
        imports = [r["result"] for r in log if "accepted" in r.get("result", {})]
        self.assertIn(committed[0], imports[0]["accepted"])
        self.assertEqual(imports[0]["status"]["window_count"], row["move_count"]+2)
        self.assertEqual([r["model_step"] for r in log if r.get("event") == "train_metrics"], [121])

    def test_controls_see_the_active_root_batch_and_exclude_a_second_job(self):
        self.create()
        settings = read_config(self.root, new=False).engine_settings

        async def exercise():
            proc = await asyncio.create_subprocess_exec(
                os.environ["XIAQI_TEST_DRIVER"], str(self.root), json.dumps(settings),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "XIAQI_TEST_PAUSE_GAMES": "0"})

            def send(key, command, **args):
                proc.stdin.write(json.dumps({"request_id":key,"command":command,**args}).encode()+b"\n")

            async def read():
                return json.loads(await asyncio.wait_for(proc.stdout.readline(), 15))

            try:
                send("w", "load_checkpoint", path=self.snapshot.path, mode="weights")
                _result(await read())
                send("s", "selfplay", games=5)
                self.assertEqual(await asyncio.wait_for(proc.stderr.readline(), 15), b"inference_started 0\n")
                send("second", "train", steps=1)
                self.assertEqual((await read())["error"]["code"], "busy")
                send("state", "status")
                send("list", "list_games")
                send("archive", "export_weights")
                send("q", "save_and_quit")
                state, games, archive, stopped, quit_reply = [await read() for _ in range(5)]
                self.assertTrue(_result(archive)["weights_only"])
                self.assertEqual(_result(archive)["model_version"], _result(state)["model_version"])
                self.assertEqual((_result(state)["task"], _result(state)["pool_allocated"]), ("selfplay", False))
                self.assertEqual(_result(games)["local_game_ids"], ["g1", "g2"])
                self.assertEqual((stopped["error"]["code"], stopped["result"]["completed_games"]), ("interrupted", 0))
                self.assertFalse(_result(quit_reply)["saved"])
                self.assertEqual(await asyncio.wait_for(proc.wait(), 10), 0)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

        asyncio.run(exercise())

    def test_staged_optimizer_returns_to_train_or_saves_dirty_progress(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            cfg = read_config(exp.root, new=False)

            async def alternate():
                async with open_engine(exp.root,cfg.engine_settings,lambda *_: None,writer_fd=exp.writer_fd) as engine:
                    _result(await engine.request("load_checkpoint", path=self.snapshot.path))
                    await refill_from_database(engine,store,cfg)
                    for step in (1,2):
                        self.assertEqual(_result(await engine.request("train",steps=1))["model_step"], step)
                        for _ in range(2):
                            events = []
                            _result(await engine.request("selfplay",games=1,on_event=events.append))
                            self.assertEqual(events[0]["game"]["model_step"], step)
                            state = _result(await engine.request("status"))
                            self.assertEqual((state["optimizer_location"],state["pool_allocated"]), ("cpu",True))
                    self.assertFalse(list(exp.root.glob("checkpoints/state-000002-*.pt")))
                    self.assertTrue(_result(await engine.request("save_and_quit"))["saved"])

            asyncio.run(alternate())
        candidate, = self.root.glob("checkpoints/state-000002-*.pt")
        self.assertEqual(self.snapshot.model_step, 0)  # 未发布的引擎文件不能隐式取代索引。
        self.run_cli("recover","go","--snapshot",str(candidate.relative_to(self.root)))
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.snapshot.model_step,3)

    def test_failure_in_next_collection_preserves_both_dirty_updates(self):
        self.create()
        insert = GameStore.append_game

        def fail_next_round(store,game):
            if game["model_step"] == 2:
                raise psycopg.IntegrityError("stop after first two updates")
            return insert(store,game)

        with patch.object(GameStore,"append_game",fail_next_round), self.assertRaisesRegex(RuntimeError,"stop after"):
            asyncio.run(run_experiment("go",new=False,runs=self.runs,mode="mixed",steps=3,show_games=0))
        self.assertEqual((self.snapshot.model_step,self.snapshot.game_id),(2,2))
        self.assertEqual(len(self.rows()),2)
        self.run_cli("resume","go","--mode","mixed","--steps","1")
        self.assertEqual((self.snapshot.model_step,self.snapshot.plan_steps),(3,3))
        self.assertEqual(len(self.rows()),4)

    def test_submission_failure_drains_and_import_rejection_stops_before_training(self):
        self.create()
        insert = GameStore.append_game
        for failure in ("failed", "unknown", "committed_after_disconnect", "rejected"):
            if failure != "failed":
                self.root = self.runs / failure
                self.run_cli("new", failure, "--config", "xiaqi/configs/small.toml", "--init-only")
            calls = []

            def submit(store, game):
                calls.append(game)
                if len(calls) == 1:
                    if failure == "failed":
                        raise psycopg.IntegrityError("injected rejection")
                    if failure == "unknown":
                        raise psycopg.OperationalError("injected connection loss")
                    if failure == "committed_after_disconnect":
                        insert(store,game)
                        raise psycopg.OperationalError("lost acknowledgement after COMMIT")
                    game["record_text"] = "81 81:0"
                return insert(store,game)

            with patch.object(GameStore,"append_game",submit), self.assertRaises(RuntimeError):
                asyncio.run(run_experiment(self.root.name, new=False, runs=self.runs, mode="mixed", steps=1))
            log = self.last_run()
            self.assertEqual(len(calls), 2)
            self.assertFalse(any(r.get("command") == "train" for r in log))
            self.assertTrue(any("saved" in r.get("result",{}) for r in log))
            summary = next(r for r in log if r["kind"] == "collection")
            self.assertEqual((summary["received"],summary["committed"]), (2,2 if failure in ("rejected", "committed_after_disconnect") else 1))
            if failure == "rejected":
                self.assertTrue(any(r.get("result",{}).get("rejected") for r in log))
                self.assertIn("复盘被拒绝",log[-1]["message"])
            else:
                self.assertEqual(summary["errors"][0]["status"],failure)
                self.assertIn("local_game_id",summary["errors"][0])
                self.assertFalse(Archive(self.root).rounds())
                self.assertFalse(Archive(self.root).summaries())

    def test_conflicting_mixed_policy_threshold_is_a_startup_error(self):
        cfg = self.config({"max_depth = 3": 'max_depth = 3\nbudget_mode = "mixed"', "unroll = 2": "unroll = 2\nmin_policy_visits = 1"})
        self.assertIn("min_policy_visits conflicts", self.run_cli("new", "go", "--config", cfg, ok=False))
