"""真实模型、PostgreSQL、前台终端与生产调度入口的第六步验收。"""

import asyncio
import json
import os
import tomllib
from pathlib import Path
from unittest.mock import Mock, patch

import psycopg

from .benchmark import measured_config
from .collection import GameDelivery
from .database import GameStore, open_database
from .database.store_test import TWO_PASSES
from .engine_client import open_engine
from .experiment import locked_experiment, read_config
from .run import _result, refill_from_database, run_experiment
from .run_test import ExperimentCase, foreground
from .search_benchmark import cache_report, shadow_misses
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
        report = cache_report(traces * 2, slots=32, row_bytes=82 * 768 * 4)
        self.assertEqual((report["requests"], report["root_only"]), (18, 16))
        self.assertEqual((report["unique_per_hand"], report["unique_per_game"]), (12, 8))
        self.assertEqual(report["sweep"][-1]["misses"], 8)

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

    def test_measured_config_carries_the_selected_budget_for_old_and_calibrated_templates(self):
        for filename in ("small.toml", "first_train.toml"):
            source = (Path("xiaqi/configs") / filename).read_text()
            for mode in ("fixed", "mixed"):
                timing = {"budget_mode": mode, "games": 32}
                selected = tomllib.loads(measured_config(source,timing))
                self.assertEqual(selected["selfplay"]["budget_mode"], mode)
                self.assertEqual(selected["benchmark"], timing)
                self.assertNotIn("min_policy_visits", selected["training"])
                self.assertEqual(selected["run"], tomllib.loads(source)["run"])

    def test_legacy_train_config_retains_its_mode_threshold_and_constant_rate(self):
        source = Path("xiaqi/configs/small.toml").read_text()
        before, after = source.split("[selfplay]")
        text = before + "[pool]" + after.split("[pool]")[1]
        text = text.replace('mode = "train"\n', "").replace("min_policy_visits = 1", "min_policy_visits = 7")
        cfg = self.runs / "legacy.toml"
        cfg.write_text(text)
        self.run_cli("new", "go", "--config", str(cfg))
        self.seed(TWO_PASSES, TWO_PASSES)
        self.run_cli("resume", "go", "--steps", "1")
        log = self.last_run()
        self.assertEqual(log[0]["operation"], "train")
        state = next(r["result"] for r in log if "min_policy_visits" in r.get("result", {}))
        self.assertEqual(state["min_policy_visits"], 7)
        self.assertEqual(next(r["learning_rate"] for r in log if r.get("event") == "train_metrics"), .0002)

    def test_duplicate_finished_event_is_counted_and_never_committed_twice(self):
        store = Mock(spec=GameStore)
        store.append_game.return_value = 7
        records = []
        delivery = GameDelivery(store,0,lambda kind,data: records.append((kind,data)))
        event = {"request_id":"s","event":"game_finished","local_game_id":"g1",
                 "game":{**TWO_PASSES,"model_step":0},"fast_moves":0,"slow_moves":0}
        delivery.receive(event)
        delivery.receive(event)
        with self.assertRaisesRegex(RuntimeError, "重复"):
            delivery.finish({"request_id":"s","result":{"completed_games":2,"model_step":0}})
        store.append_game.assert_called_once()
        self.assertEqual((records[-1][1]["received"],records[-1][1]["committed"]), (2,1))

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
            "min_policy_visits = 1": "", "max_depth = 3": 'max_depth = 1\nbudget_mode = "mixed"',
            "max_moves = 6": "max_moves = 1", "unroll = 2": "unroll = 0",
            "batch_size = 4": "batch_size = 16", "min_train_windows = 4": "min_train_windows = 16",
            "target_windows = 8": "target_windows = 16", "games_per_round = 2": "games_per_round = 8",
            "train_steps_per_round = 2": "train_steps_per_round = 1", 'mode = "train"': 'mode = "mixed"',
            "lr = 0.0002": "lr = 0.0002\nwarmup_steps = 30",
        })
        self.run_cli("new", "go", "--config", cfg, "--steps", "2")
        log = self.last_run()
        rounds = [r for r in log if r["kind"] == "collection"]
        self.assertEqual([(r["model_step"], r["committed"]) for r in rounds], [(0,8), (0,8), (1,8)])
        rows = sorted(self.rows(), key=lambda r: r["game_id"])
        budgets = [sum(int(v.split(":")[1]) for v in g["record_text"].split()[1:]) for g in rows]
        self.assertEqual(set(budgets), {100, 400})
        self.assertEqual([r["model_step"] for r in rows], [0]*16+[1]*8)
        for i, r in enumerate(rounds):
            moves = budgets[i*8:(i+1)*8]
            self.assertEqual((r["fast_moves"], r["slow_moves"]), (moves.count(100), moves.count(400)))
            self.assertEqual((r["simulations"], r["prepared_roots"]), (sum(moves), 8))
        metrics = [r for r in log if r.get("event") == "train_metrics"]
        self.assertEqual(len(metrics), 2)
        for i, metric in enumerate(metrics):
            self.assertAlmostEqual(metric["learning_rate"], .0002*(i+1)/30)
            heads = metric["heads"]
            self.assertEqual(heads["policy"]["full"]["count"], budgets[i*8:i*8+16].count(400))
            for head in ("value", "score"):
                self.assertEqual(heads[head]["full"]["count"], 16)
        imported = [r["result"]["status"] for r in log if "accepted" in r.get("result", {})]
        self.assertEqual([(p["window_count"],p["ready"]) for p in imported], [(8,False),(16,True),(16,True)])
        self.run_cli("resume", "go", "--mode", "train", "--steps", "1")
        state = next(r["result"] for r in self.last_run() if "optimizer_location" in r.get("result", {}))
        self.assertEqual(state["min_policy_visits"], 400)
        self.assertAlmostEqual(next(r["learning_rate"] for r in self.last_run() if r.get("event") == "train_metrics"),
                               .0002*3/30)

    def test_collect_only_interrupt_drains_second_request_and_uses_no_training_resources(self):
        # 至少两手才能在下一盘的根批结束后仍有在途搜索。一手上限会在根批内直接按棋规完局。
        cfg = self.config({"parallel_games = 2": "parallel_games = 1", "max_moves = 6": "max_moves = 2"})
        self.run_cli("new", "go", "--config", cfg)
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
        self.assertEqual(replies[-2]["error"]["code"], "interrupted")
        self.assertEqual(replies[-2]["result"]["completed_games"], 1)
        self.assertEqual(replies[-1]["result"], {"model_step":0, "saved":False})
        self.assertFalse(any(r.get("command") == "add_games" for r in log))
        self.run_cli("resume", "go", "--mode", "collect", "--games", "1")
        seeds = [r for r in self.last_run() if r["kind"] == "collection_seed"]
        self.assertEqual((seeds[0]["latest_game_id"], seeds[0]["selfplay_seed"]), (3,45))
        self.assertEqual(len(self.rows()), 4)

    def test_commit_then_kill_recovers_from_120_and_imports_the_121_game(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        self.run_cli("resume", "go", "--steps", "120")
        committed = []
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            cfg = read_config(exp.root, new=False)

            async def crash():
                async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
                    _result(await engine.request("load_checkpoint", path="checkpoints/step-000120.pt"))
                    await refill_from_database(engine, store, cfg)
                    self.assertEqual(_result(await engine.request("train", steps=1))["model_step"], 121)

                    def interrupt(event):
                        if not committed:
                            committed.append(store.append_game(event["game"]))
                            engine._process.kill()  # SIGKILL 同步点位于真实 COMMIT 与 add_games/save 之间。

                    await engine.request("selfplay", games=8, on_event=interrupt)

            with self.assertRaises(ConnectionError):
                asyncio.run(crash())
        self.assertFalse((self.root / "checkpoints/step-000121.pt").exists())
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
                send("w", "load_checkpoint", path="checkpoints/step-000000.pt", mode="weights")
                _result(await read())
                send("s", "selfplay", games=5)
                self.assertEqual(await asyncio.wait_for(proc.stderr.readline(), 15), b"inference_started 0\n")
                send("second", "train", steps=1)
                self.assertEqual((await read())["error"]["code"], "busy")
                send("state", "status")
                send("list", "list_games")
                send("q", "save_and_quit")
                state, games, stopped, quit_reply = [await read() for _ in range(4)]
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
                    _result(await engine.request("load_checkpoint", path="checkpoints/step-000000.pt"))
                    await refill_from_database(engine,store,cfg)
                    for step in (1,2):
                        self.assertEqual(_result(await engine.request("train",steps=1))["model_step"], step)
                        for _ in range(2):
                            events = []
                            _result(await engine.request("selfplay",games=1,on_event=events.append))
                            self.assertEqual(events[0]["game"]["model_step"], step)
                            state = _result(await engine.request("status"))
                            self.assertEqual((state["optimizer_location"],state["pool_allocated"]), ("cpu",True))
                    self.assertFalse((exp.root / "checkpoints/step-000002.pt").exists())
                    self.assertTrue(_result(await engine.request("save_and_quit"))["saved"])

            asyncio.run(alternate())
        self.run_cli("resume", "go", "--steps", "1")
        self.assertTrue((self.root / "checkpoints/step-000003.pt").is_file())

    def test_submission_failure_drains_and_import_rejection_stops_before_training(self):
        self.create()
        insert = GameStore.append_game
        for failure in ("failed", "unknown", "rejected"):
            calls = []

            def submit(store, game):
                calls.append(game)
                if len(calls) == 1:
                    if failure == "failed":
                        raise psycopg.IntegrityError("injected rejection")
                    if failure == "unknown":
                        raise psycopg.OperationalError("injected connection loss")
                    game["record_text"] = "81 81:0"
                return insert(store,game)

            with patch.object(GameStore,"append_game",submit), self.assertRaises(RuntimeError):
                asyncio.run(run_experiment("go", new=False, runs=self.runs, mode="mixed", steps=1))
            log = self.last_run()
            self.assertEqual(len(calls), 2)
            self.assertFalse(any(r.get("command") == "train" for r in log))
            self.assertTrue(any("saved" in r.get("result",{}) for r in log))
            summary = next(r for r in log if r["kind"] == "collection")
            self.assertEqual((summary["received"],summary["committed"]), (2,2 if failure == "rejected" else 1))
            if failure == "rejected":
                self.assertTrue(any(r.get("result",{}).get("rejected") for r in log))
                self.assertIn("复盘被拒绝",log[-1]["message"])
            else:
                self.assertEqual(summary["errors"][0]["status"],failure)
                self.assertIn("local_game_id",summary["errors"][0])
                self.assertFalse(Archive(self.root).rounds())
                self.assertFalse(Archive(self.root).summaries())

    def test_conflicting_mixed_policy_threshold_is_a_startup_error(self):
        cfg = self.config({"max_depth = 3": 'max_depth = 3\nbudget_mode = "mixed"'})
        self.assertIn("min_policy_visits conflicts", self.run_cli("new", "go", "--config", cfg, ok=False))
