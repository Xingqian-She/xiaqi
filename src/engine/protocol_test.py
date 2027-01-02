"""针对真实小模型子进程检查 JSONL 回执、状态与步边界。"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from xiaqi.engine.client import DEFAULT_ENGINE, open_engine, result
from xiaqi.engine.probe import probe_roots
from xiaqi.engine.replay import replay
from xiaqi.evaluate import summarize

from .test_inputs import game, multi_settings, settings


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.messages = []

    def engine(self, minimum=4):
        return open_engine(self.root, settings(minimum), lambda d, m: self.messages.append((d, m)))

    async def test_effective_rules_and_training_admission_follow_each_pool(self):
        cfg = multi_settings()
        cfg["engine"].update(experiment_id="managed", config_hash="configuration", selfplay_seed=72)
        cfg["selfplay"].pop("max_moves")
        cfg["selfplay"]["by_size"] = {"13": {"komi": 0, "max_moves": 10, "parallel_games": 3}}
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            settings = result(await engine.request("status"))["settings"]
            nine, other = (settings["by_size"][n] for n in ("9", "13"))
            self.assertEqual((settings["seed"], settings["selfplay_seed"]), (42, 72))
            self.assertEqual((nine["komi"], nine["max_moves"], nine["parallel_games"]), (7, 163, 2))
            self.assertEqual((other["komi"], other["max_moves"], other["parallel_games"]), (0, 10, 3))
            valid = dict(game(1), board_size=13, record_text="169\n169", max_moves=10, komi=0, black_result=0)
            bad = [dict(valid, game_id=2, max_moves=11), dict(valid, game_id=3, komi=7, black_result=-1),
                   dict(valid, game_id=4, ko_rule="situational")]
            added = result(await engine.request("add_games", games=[*bad, valid]))
            self.assertEqual(added["accepted"], [1])
            self.assertEqual([(r["game_id"], r["field"]) for r in added["rejected"]],
                             [(2, "max_moves"), (3, "komi"), (4, "ko_rule")])
            self.assertEqual(result(await engine.request("value_probe", game=bad[1]))["rows"][0]["target"], -1)
            result(await engine.request("save_and_quit"))

    async def test_export_reuses_verified_version_and_protects_both_names(self):
        async with self.engine() as engine:
            primary = result(await engine.request("export_weights"))
            self.assertEqual(result(await engine.request("export_weights")), primary)
            main = self.root / primary["path"]
            original = main.read_bytes()
            result(await engine.request("save_and_quit"))
        async with self.engine() as engine:
            other = result(await engine.request("export_weights"))
            self.assertTrue(other["path"].endswith("-" + other["model_version"] + ".pt"))
            self.assertEqual(result(await engine.request("export_weights")), other)
            suffix = self.root / other["path"]
            for bad in (original, b"damaged"):
                suffix.write_bytes(bad)
                self.assertFalse((await engine.request("export_weights"))["ok"])
                self.assertEqual(suffix.read_bytes(), bad)
            suffix.unlink()
            suffix.symlink_to(main)
            self.assertFalse((await engine.request("export_weights"))["ok"])
            self.assertTrue(suffix.is_symlink())
            self.assertEqual(main.read_bytes(), original)
            main.write_bytes(b"broken primary")
            suffix.unlink()
            self.assertFalse((await engine.request("export_weights"))["ok"])
            self.assertFalse(suffix.exists())
            result(await engine.request("save_and_quit"))

    async def test_resign_request_effective_policy_exempt_rng_and_invalid_indices(self):
        config = settings()
        config["selfplay"]["root_noise_fraction"] = .25
        async with open_engine(self.root, config, lambda *_: None) as engine:
            for options in ({"resign_allowed": []}, {"resign_threshold": -.95},
                            {"resign_allowed": [1, 1], "resign_threshold": -.95},
                            {"resign_allowed": [0], "resign_threshold": None},
                            {"resign_allowed": [3], "resign_threshold": -.95},
                            {"resign_allowed": [1], "resign_threshold": -.75}):
                reply = await engine.request("selfplay", games=3, **options)
                self.assertEqual(reply["error"]["code"], "invalid_request")
            before, after = [], []
            for games, threshold in [(before, None), (after, -.98)]:
                reply = await engine.request("selfplay", games=3, trial_resign=True, collection_id=42,
                                             resign_allowed=[], resign_threshold=threshold,
                                             on_event=lambda e: games.append(e["game"]))
                report = reply["result"]["resignation"]
                self.assertEqual(report["enabled"], threshold is not None)
                self.assertEqual(report["exempt"]["games"], 3 if threshold else 0)
                self.assertEqual([r["threshold"] for r in report["natural"]["rows"]], [-.9, -.95, -.98, -.99])
            self.assertEqual(report["threshold"], -.98)
            self.assertEqual(before, after)
            await engine.request("save_and_quit")

    async def test_probe_replays_real_histories_without_delivering_games_or_changing_collection(self):
        async def collect(probe):
            games = []
            directory = self.root / ("probe" if probe else "direct")
            directory.mkdir()
            async with open_engine(directory, settings(), lambda d, m: self.messages.append((d, m))) as engine:
                if probe:
                    for invalid in ([], [[0, 0]], [[81, 81]]):
                        with self.assertRaises(RuntimeError):
                            await probe_roots(engine, invalid)
                    result = await probe_roots(engine, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
                    self.assertEqual((result["prepared_roots"], result["root_backups"]), (2, 8))
                    # 两盘都只余一手，所有路径直接触发棋规终局。
                    self.assertEqual(result["forwards"]["decoder_prefix"]["samples"], 0)
                    self.assertEqual(result["forwards"]["encoder"]["samples"], 2)
                    result = await probe_roots(engine, [[], []])
                    self.assertGreater(result["forwards"]["decoder_prefix"]["samples"], 0)
                    self.assertEqual(result["encoder_cache"]["hits"], result["forwards"]["decoder_prefix"]["samples"])
                    self.assertFalse(any(m.get("event") == "game_finished" for _, m in self.messages))
                reply = await engine.request("selfplay", games=2, on_event=games.append)
                self.assertEqual(reply["result"]["completed_games"], 2)
                self.assertTrue((await engine.request("save_and_quit"))["ok"])
            return [(g["local_game_id"], g["game"]["record_text"]) for g in games]

        self.assertEqual(await collect(True), await collect(False))

    async def test_board_size_is_checked_before_work_and_during_import(self):
        async with self.engine() as engine:
            state = (await engine.request("status"))["result"]
            self.assertEqual(state["board_size"], 9)
            for command, args in (("selfplay", dict(games=1)), ("train", dict(steps=1)),
                                  ("add_games", dict(games=[game(1)])), ("search_probe", dict(prefixes=[[]])),
                                  ("eval_move", dict(prefix=[], budget=1))):
                for size in (13, 10, 9., True, None):
                    with self.subTest(command=command, size=size):
                        reply = await engine.request(command, board_size=size, **args)
                        self.assertEqual(reply["error"]["code"], "invalid_request")
                        self.assertIn("board_size", reply["error"]["message"])
            self.assertEqual((await engine.request("status"))["result"], state)
            other = dict(game(1), board_size=13, record_text="169\n169")
            added = (await engine.request("add_games", games=[other, game(1), other]))["result"]
            self.assertEqual(added["accepted"], [1])
            self.assertEqual(added["duplicates"], [])
            self.assertEqual([r["field"] for r in added["rejected"]], ["board_size", "board_size"])
            await engine.request("save_and_quit")

    def test_pool_settings_fail_preflight_before_model_allocation(self):
        cfg = multi_settings()
        extra, primary = cfg["pools"]
        for fields, reason in [
            (dict(pool=primary), "exactly one"),
            (dict(pools=[]), "empty"),
            (dict(pools=[extra]), "board_size"),
            (dict(pools=[primary, primary]), "duplicate"),
            (dict(pools=[primary, dict(extra, board_size=10)]), "board_size"),
            (dict(pools=[primary, dict(extra, board_size=True)]), "board_size"),
            (dict(pools=[primary, dict(extra, min_train_windows=4)]), "min_train_windows"),
            (dict(pools=[primary, dict(extra, typo=1)]), "unknown option"),
            (dict(pools=[dict(primary, target_windows=3, min_train_windows=1)]), "batch_size"),
        ]:
            with self.subTest(fields=fields):
                check = subprocess.run(
                    [os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE), "--check", json.dumps({**cfg, **fields})],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(check.returncode, 0)
                self.assertIn(reason, check.stderr)

    async def test_mixed_import_receipts_and_default_train_uses_only_the_active_pool(self):
        thirteen = dict(game(3), board_size=13, record_text="169 169:1\n169")
        async with open_engine(self.root, multi_settings(), lambda *_: None) as engine:
            initial = result(await engine.request("status", include_games=True))
            self.assertFalse(initial["pool_allocated"])
            self.assertEqual([p["board_size"] for p in initial["pools"]], [13, 9])
            for args in (dict(games=[thirteen, {"game_id": True}]), dict(games=[], board_size=19)):
                self.assertEqual((await engine.request("add_games", **args))["error"]["code"], "invalid_request")
            self.assertEqual(result(await engine.request("status", include_games=True)), initial)

            other = dict(thirteen, board_size=19, game_id=4, record_text="361\n361")
            invalid = dict(game(5), record_text="81\n81 81:0")
            rows = [thirteen, other, game(1), {"game_id": 6}, invalid, thirteen, game(3), game(1)]
            reply = result(await engine.request("add_games", games=rows))
            self.assertEqual(reply["accepted"], [3, 1])
            self.assertEqual(reply["duplicates"], [3, 1])
            self.assertEqual([(r["game_id"], r["field"]) for r in reply["rejected"]],
                             [(4, "board_size"), (6, "board_size"), (5, "record_text"), (3, "board_size")])
            self.assertEqual([p["ready"] for p in reply["pools"]], [True, False])
            self.assertTrue(all("games" not in p for p in reply["pools"]))
            self.assertFalse(reply["status"]["ready"])
            self.assertEqual(result(await engine.request("train", steps=1))["completed_steps"], 0)
            collected = result(await engine.request("selfplay", board_size=13, games=1))
            self.assertEqual((collected["board_size"], collected["completed_games"]), (13, 1))
            # 本次采棋可以选 13 路，默认训练仍绑定 9 路，显式选池须用 batches。
            invalid = await engine.request("train", board_size=13, steps=1)
            self.assertEqual(invalid["error"]["code"], "invalid_request")
            self.assertEqual(result(await engine.request("train", steps=1))["completed_steps"], 0)
            checked = result(await engine.request("add_games", board_size=13, games=[game(5), dict(thirteen, game_id=4)]))
            self.assertEqual(checked["accepted"], [4])
            self.assertEqual(checked["rejected"][0]["field"], "board_size")
            self.assertEqual(result(await engine.request("add_games", games=[game(5)]))["accepted"], [5])
            self.assertEqual(result(await engine.request("train", steps=1))["completed_steps"], 1)
            result(await engine.request("unload_replay_buffer"))
            state = result(await engine.request("status", include_games=True))
            self.assertEqual(state["pools"], initial["pools"])
            self.assertFalse(state["pool_allocated"])
            result(await engine.request("save_and_quit"))

    async def test_all_six_pools_can_coexist_with_nineteen_as_the_training_board(self):
        cfg = settings()
        cfg["selfplay"]["board_size"] = 19
        sizes = (9, 11, 13, 15, 17, 19)
        pool = cfg.pop("pool")
        cfg["pools"] = [dict(pool, board_size=n) for n in sizes]
        games = [dict(game(n), board_size=n, record_text=f"{n*n} {n*n}:1\n{n*n}") for n in sizes]
        games.append(dict(games[-1], game_id=20))
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            added = result(await engine.request("add_games", games=games))
            self.assertEqual(added["accepted"], [*sizes, 20])
            self.assertEqual([p["board_size"] for p in added["pools"] if p["ready"]], [19])
            self.assertEqual(result(await engine.request("train", steps=1))["completed_steps"], 1)
            result(await engine.request("add_games", games=[dict(g, game_id=g["game_id"] + 20) for g in games[:5]]))
            batches = [dict(board_size=n, batch_size=2, mini_batch_size=1, unroll=k)
                       for k, n in enumerate(reversed(sizes))]
            events = []
            reply = result(await engine.request("train", steps=1, batches=batches, on_event=events.append))
            self.assertEqual(reply, dict(completed_steps=1, model_step=2))
            self.assertEqual(len(events), 1)
            self.assertEqual([b["board_size"] for b in events[0]["batches"]], list(reversed(sizes)))
            self.assertEqual([len(b["heads"]["policy"]["by_depth"]) for b in events[0]["batches"]], list(range(1, 7)))
            result(await engine.request("save_and_quit"))

    async def test_six_sizes_evaluation_and_default_move_limits(self):
        for n in (9, 11, 13, 15, 17, 19):
            with self.subTest(n=n):
                root = self.root / str(n)
                root.mkdir()
                cfg = settings()
                options = cfg["selfplay"]
                options.pop("max_moves")
                options.update(board_size=n, resign_enabled=True, resign_threshold=1.,
                               resign_turns=1, resign_disable_probability=0.)
                stop = n*n
                async with open_engine(root, cfg, lambda *_: None) as engine:
                    events = []
                    result = await engine.request("selfplay", games=1, on_event=events.append)
                    self.assertEqual(result["result"]["board_size"], n)
                    row = events[0]["game"]
                    self.assertEqual((row["board_size"], row["max_moves"]), (n, 2*stop+1))
                    # 若把大盘上的 81 误解为 pass，此前缀会因连续双停而被拒绝。
                    prefix = [stop-1, stop, 81] if n > 9 else [stop-1, 81]
                    reply = await engine.request("eval_move", board_size=n, prefix=prefix, budget=2)
                    self.assertTrue(reply["ok"], reply)
                    move = reply["result"]
                    self.assertEqual(move["board_size"], n)
                    self.assertTrue(0 <= move["action"] <= stop)
                    self.assertNotEqual(move["action"], stop-1)
                    probe = await engine.request("search_probe", board_size=n, prefixes=[prefix])
                    self.assertEqual(probe["result"]["board_size"], n)
                    record = dict(game(1), board_size=n, move_count=3, black_result=1,
                                  record_text=f"{stop-1}\n{stop}\n{stop}")
                    values = (await engine.request("value_probe", game=record))["result"]["rows"]
                    self.assertEqual([r["target"] for r in values], [1, -1, 1])
                    await engine.request("save_and_quit")

    async def test_legacy_checkpoint_headers_fail_before_changing_live_model_or_optimizer(self):
        async with self.engine() as engine:
            result(await engine.request("add_games", games=[game(1), game(2)]))
            result(await engine.request("train", steps=1))
            saved = result(await engine.request("save"))
            exported = result(await engine.request("export_weights"))
            before = result(await engine.request("status"))
            self.assertEqual(before["settings"]["model"], settings()["model"])
            expected = result(await engine.request("eval_move", prefix=[0], budget=2))
            for source, suffix in [(saved, "mt19937_64"), (exported, "weights")]:
                # 构造旧格式标记及对应的正确 CRC，确保错误来自版本检查。
                data = (self.root / source["path"]).read_bytes()
                self.assertTrue(data.startswith(b"XIAQI-7/"))
                fields = data[:1016].split()
                fields[0] = f"XIAQI-6/row-major-cls-pi-root-0/{suffix}".encode()
                del fields[8:11]  # 旧规格只有 encoder_layers 和 decoder_layers
                header = b" ".join(fields).ljust(1016)
                path = self.root / "legacy.pt"
                path.write_bytes(header + f"{zlib.crc32(header):08x}".encode() + data[1024:])
                for mode in ("resume", "weights"):
                    reply = await engine.request("load_checkpoint", path=path.name, mode=mode)
                    self.assertFalse(reply["ok"])
                    self.assertIn("XIAQI-6/", str(reply["error"]))
                    self.assertEqual(result(await engine.request("status")), before)
                    self.assertEqual(result(await engine.request("eval_move", prefix=[0], budget=2)), expected)
            self.assertEqual(result(await engine.request("train", steps=1))["model_step"], 2)
            result(await engine.request("save_and_quit"))

    async def test_updated_export_alone_finishes_a_game_in_a_fresh_process(self):
        async with self.engine() as engine:
            result(await engine.request("add_games", games=[game(1), game(2)]))
            result(await engine.request("train", steps=1))
            exported = result(await engine.request("export_weights"))
            self.assertTrue(exported["path"].startswith("weights/"))
            result(await engine.request("save_and_quit"))
        async with self.engine() as engine:
            loaded = result(await engine.request("load_checkpoint", path=exported["path"], mode="weights",
                                                 snapshot_id=exported["snapshot_id"]))
            self.assertEqual(loaded, dict(exported, mode="weights"))
            status = result(await engine.request("status"))
            self.assertEqual((status["model_step"], status["model_version"]), (1, exported["model_version"]))
            self.assertEqual(status["optimizer_location"], "weights_only")
            self.assertFalse(status["pool_allocated"])
            self.assertEqual((await engine.request("train", steps=1))["error"]["code"], "training_state_required")
            rules = status["settings"]["by_size"]["9"]
            prefix = [20, 60]  # C3、G7
            while len(prefix) < rules["max_moves"]:
                move = result(await engine.request("eval_move", prefix=prefix, budget=3))
                prefix.append(move["action"])
                if move["terminal"]:
                    break
            self.assertTrue(move["terminal"])
            self.assertFalse(result(await engine.request("save_and_quit"))["saved"])
        ending = "two_passes" if prefix[-2:] == [81, 81] else "move_limit"
        record = dict(game_id=1, model_step=loaded["model_step"], board_size=9, komi=rules["komi"],
                      ko_rule=rules["ko_rule"], max_moves=rules["max_moves"], move_count=len(prefix),
                      black_result=move["black_result"], end_reason=ending, record_text="\n".join(map(str, prefix)))
        frame, = replay([record])
        self.assertEqual([m["id"] for m in frame["moves"]], prefix)
        self.assertEqual(frame["black_margin"], move["black_margin"])
        self.assertEqual(frame["black_result"], move["black_result"])

    async def test_eval_move_is_deterministic_and_uses_the_actual_rules(self):
        async with self.engine() as engine:
            prefix = [0, 2, 4, 6, 8]  # small.toml 的第六手触发上限
            a = (await engine.request("eval_move", prefix=prefix, budget=4))["result"]
            b = (await engine.request("eval_move", prefix=prefix, budget=4))["result"]
            self.assertEqual(a, b)
            self.assertTrue(a["terminal"])
            margin = a["black_margin"]
            self.assertEqual(a["black_result"], (margin > 0) - (margin < 0))
            for invalid in ([0, 0], [81, 81], [1.5]):
                self.assertFalse((await engine.request("eval_move", prefix=invalid, budget=4))["ok"])
            await engine.request("save_and_quit")

    async def test_value_probe_uses_turn_perspective_and_leaves_the_pool_unallocated(self):
        async with self.engine() as engine:
            async def probe(record):
                reply = await engine.request("value_probe", game=record)
                self.assertTrue(reply["ok"], reply)
                rows = reply["result"]["rows"]
                for i, row in enumerate(rows):
                    self.assertEqual(set(row), {"ply", "target", "v"})
                    self.assertEqual(row["ply"], i)
                    self.assertTrue(-1 <= row["v"] <= 1)
                return rows

            rows = await probe(dict(game(1), komi=7.5))
            self.assertEqual([row["target"] for row in rows], [-1, 1])
            draw = await probe(dict(game(2), komi=0, black_result=0))
            self.assertEqual([row["target"] for row in draw], [0, 0])
            resign = dict(game(3), record_text="0", move_count=1, black_result=1, end_reason="resignation")
            row, = await probe(resign)
            self.assertEqual(row["target"], 1)
            self.assertEqual(await probe(dict(resign, record_text="", move_count=0, black_result=-1)), [])
            self.assertFalse((await engine.request("status"))["result"]["pool_allocated"])
            await engine.request("save_and_quit")

    def test_value_brier_counts_a_draw_as_half_a_win(self):
        rows = [{"v": 1, "target": 1}, {"v": -1, "target": 0}, {"v": 1, "target": -1}]
        self.assertEqual(summarize(rows), {"roots": 3, "value_brier": 1.25 / 3})
        with self.assertRaises(ValueError):
            summarize([])

    async def test_four_move_trace_keeps_the_slow_mask_and_restores_values(self):
        cfg = settings()
        cfg["training"].update(unroll=5)
        cfg["selfplay"].update(budget_mode="mixed", fast_budget=100, slow_budget=600)
        traced = dict(game(51), move_count=4, record_text="40 40:420 31:180\n41 41:60 22:40\n"
                                                          "81 81:540 31:60\n81 81:100")
        metrics = []
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            state = (await engine.request("add_games", games=[traced]))["result"]
            self.assertEqual(state["accepted"], [51])
            before = (await engine.request("value_probe", game=traced))["result"]["rows"]
            self.assertEqual([r["target"] for r in before], [-1, 1, -1, 1])
            self.assertTrue((await engine.request("train", steps=1, on_event=metrics.append))["ok"])
            heads = metrics[0]["heads"]
            self.assertEqual([s["count"] for s in heads["policy"]["by_depth"]], [2, 1, 1, 0, 0, 0])
            self.assertEqual(set(heads), {"policy", "value"})
            self.assertEqual([s["count"] for s in heads["value"]["by_depth"]], [4, 4, 3, 2, 1, 0])
            self.assertEqual([heads[h]["weight"] for h in ("policy", "value")], [1, 1])
            after = (await engine.request("value_probe", game=traced))["result"]["rows"]
            self.assertNotEqual(before[0]["v"], after[0]["v"])
            saved = (await engine.request("save_and_quit"))["result"]
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            self.assertTrue((await engine.request("load_checkpoint", path=saved["path"],
                                                  snapshot_id=saved["snapshot_id"]))["ok"])
            self.assertEqual((await engine.request("value_probe", game=traced))["result"]["rows"], after)
            await engine.request("save_and_quit")

    async def test_fixed_pool_overfit_with_failing_trace(self):
        cfg = settings()
        cfg["model"].update(board_rope_base=24.,depth_rope_base=14.)
        cfg["optimizer"]["warmup_steps"] = 30
        failed, metrics = [], []
        def trace(direction, message):
            if message.get("event") == "train_metrics":
                failed.append(message["model_step"])
                raise OSError("injected trace failure")
        async with open_engine(self.root,cfg,trace) as engine:
            await engine.request("add_games", games=[game(1),game(2)])
            reply = await engine.request("train",steps=160,on_event=metrics.append)
            self.assertEqual(reply["result"]["model_step"],160)
            self.assertEqual(failed,[1])
            self.assertEqual(len(metrics),160)
            self.assertLess(metrics[-1]["total_loss"],metrics[0]["total_loss"]*.2)
            saved = (await engine.request("save_and_quit"))["result"]
        async with open_engine(self.root,cfg,lambda *_:None) as engine:
            loaded = await engine.request("load_checkpoint",path=saved["path"])
            self.assertEqual(loaded["result"]["model_step"],160)
            await engine.request("save_and_quit")

    async def test_both_gates_and_partial_page(self):
        for minimum, games in ((2, [game(1)]), (6, [game(1), game(2)])):
            async with self.engine(minimum) as engine:
                added = (await engine.request("add_games", games=games))["result"]
                result = (await engine.request("train", steps=2))["result"]
                self.assertEqual(result, {"completed_steps": 0, "model_step": 0, "pool": added["status"]})
                self.assertEqual(result["pool"]["ready"], minimum == 2)
                bad = {**game(4), "record_text": "81\n81 81:0"}
                mixed = (await engine.request("add_games", games=[games[0], bad, game(3)]))["result"]
                self.assertEqual(mixed["duplicates"], [1])
                self.assertEqual(mixed["accepted"], [3])
                self.assertEqual((mixed["rejected"][0]["game_id"], mixed["rejected"][0]["line"]), (4, 2))
                self.assertEqual((await engine.request("train", steps=1))["result"]["model_step"], 1)
                self.assertTrue((await engine.request("save_and_quit"))["result"]["saved"])

    async def test_release_restore_and_read_only_rights(self):
        games = [game(1), game(2)]
        async with self.engine() as engine:
            self.assertEqual((await engine.request("status"))["result"]["optimizer_location"], "fresh")
            add = (await engine.request("add_games", games=games))["result"]
            for step, target in enumerate(("cpu", "disk"), 1):
                self.assertEqual((await engine.request("train", steps=1))["result"]["model_step"], step)
                self.assertEqual((await engine.request("status"))["result"]["optimizer_location"], "device")
                unload = (await engine.request("unload_optimizer", target=target))["result"]
                self.assertEqual(unload["model_step"], step)
                status = (await engine.request("status"))["result"]
                self.assertEqual(status["optimizer_location"], target)
                self.assertEqual(status["pool"], add["status"])
            empty = (await engine.request("unload_replay_buffer"))["result"]
            self.assertEqual(empty, {"ready": False, "window_count": 0, "game_count": 0})
            self.assertEqual((await engine.request("add_games", games=games))["result"], add)
            self.assertEqual((await engine.request("train", steps=1))["result"]["model_step"], 3)
            saved = (await engine.request("save"))["result"]
            self.assertRegex(saved["path"], r"^checkpoints/state-000003-[0-9a-f]{32}\.pt$")
            self.assertFalse((await engine.request("save_and_quit"))["result"]["saved"])
        metrics = [m for d, m in self.messages if d == "receive" and m.get("event") == "train_metrics"]
        self.assertEqual([m["model_step"] for m in metrics], [1, 2, 3])
        for head in metrics[-1]["heads"].values():
            self.assertEqual(sum(d["count"] for d in head["by_depth"]), head["full"]["count"])
        async with self.engine() as engine:
            await engine.request("load_checkpoint", path=saved["path"])
            status = (await engine.request("status"))["result"]
            self.assertEqual(status["model_step"], 3)
            self.assertEqual(status["optimizer_location"], "cpu")
            self.assertEqual(status["last_checkpoint"], saved)
            self.assertEqual((await engine.request("save_and_quit"))["result"], {**saved, "saved": False})
        async with self.engine() as engine:
            await engine.request("load_checkpoint", path=saved["path"], mode="weights")
            self.assertEqual((await engine.request("status"))["result"]["optimizer_location"], "weights_only")
            for command, args in (("train", {"steps": 1}), ("save", {})):
                self.assertEqual((await engine.request(command, **args))["error"]["code"], "training_state_required")
            self.assertEqual((await engine.request("save_and_quit"))["result"], {"saved": False, "model_step": 3})

    async def test_failed_quit_keeps_process_and_retry_clears_error(self):
        async with self.engine() as engine:
            previous = (await engine.request("save"))["result"]
            await engine.request("add_games", games=[game(1), game(2)])
            await engine.request("train", steps=1)
            obstacle = self.root / "checkpoints"
            obstacle.rename(self.root / "hold")
            obstacle.touch()
            error = (await engine.request("save_and_quit"))["error"]
            self.assertEqual(error["code"], "save_failed")
            self.assertEqual(error["last_checkpoint"], previous)
            self.assertEqual((await engine.request("status"))["result"]["last_save_error"], error)
            obstacle.unlink()
            (self.root / "hold").rename(obstacle)
            written = (await engine.request("save"))["result"]
            status = (await engine.request("status"))["result"]
            self.assertIsNone(status["last_save_error"])
            self.assertEqual(status["last_checkpoint"], written)
            self.assertEqual((await engine.request("save_and_quit"))["result"], {**written, "saved": False})

    async def test_same_step_replacement_requires_writing_current_snapshot(self):
        async with self.engine() as engine:
            original = (await engine.request("save_and_quit"))["result"]
        other = self.root / "other"
        other.mkdir()
        config = settings()
        config["engine"]["seed"] += 1
        async with open_engine(other, config, lambda *_: None) as engine:
            replacement = (await engine.request("save_and_quit"))["result"]
        async with self.engine() as engine:
            await engine.request("load_checkpoint", path=original["path"])
            shutil.copyfile(other / replacement["path"], self.root / original["path"])
            result = (await engine.request("save_and_quit"))["result"]
            self.assertTrue(result["saved"])
            self.assertEqual(result["model_version"], original["model_version"])
            self.assertNotEqual(result["path"], original["path"])
            self.assertTrue((self.root/result["path"]).is_file())

    async def test_disconnect_drains_the_final_request_then_reports_eof(self):
        # 最后一条消息没有换行。读到 EOF 仍应先回答已收的命令，再报告非正常关闭。
        request = json.dumps({"request_id": "last", "command": "status"})
        proc = await asyncio.create_subprocess_exec(
            os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE), str(self.root), json.dumps(settings()),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        output, _ = await asyncio.wait_for(proc.communicate(request.encode()), 20)
        self.assertEqual(proc.returncode, 1)
        reply = json.loads(output)
        self.assertEqual(reply["request_id"], "last")
        self.assertEqual(result(reply)["model_step"], 0)
        self.assertFalse((self.root / "checkpoints").exists())

    async def test_input_errors_busy_and_controls_during_backward(self):
        await self._check_controls(settings(), [game(1), game(2)], {})

    async def test_controls_queued_in_first_pool_wait_for_the_whole_joint_step(self):
        rows = [game(1), game(2), dict(game(3), board_size=13, record_text="169 169:1\n169")]
        batches = [dict(board_size=9, batch_size=4, mini_batch_size=2),
                   dict(board_size=13, batch_size=2, mini_batch_size=1, unroll=0)]
        await self._check_controls(multi_settings(), rows, dict(batches=batches))

    async def _check_controls(self, config: dict, rows: list[dict], train_args: dict) -> None:
        """在首个分块反向中排队保存与退出，检查完整步的指标、进度和回执顺序。"""
        proc = await asyncio.create_subprocess_exec(
            os.environ["XIAQI_TEST_DRIVER"], str(self.root), json.dumps(config),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "XIAQI_TEST_PAUSE_STEP": "1"})

        def send(id, cmd, **args):
            proc.stdin.write(json.dumps({"request_id": id, "command": cmd, **args}).encode() + b"\n")

        async def read():
            return json.loads(await asyncio.wait_for(proc.stdout.readline(), 15))

        try:
            proc.stdin.write(b"not-json\n{}\n")
            for _ in range(2):
                self.assertIsNone((await read())["request_id"])
            send("a", "add_games", games=rows)
            self.assertTrue((await read())["ok"])
            send("a", "status")
            self.assertIsNone((await read())["request_id"])
            send("t", "train", steps=3, **train_args)
            self.assertEqual(await asyncio.wait_for(proc.stderr.readline(), 20), b"backward_started 1\n")
            send("b", "unload_replay_buffer")
            self.assertEqual((await read())["error"]["code"], "busy")
            send("s", "status")
            send("p", "save")
            send("q", "save_and_quit")
            metric, status, saved, train, quit = [await read() for _ in range(5)]
            self.assertEqual((metric["event"], metric["request_id"], metric["model_step"]), ("train_metrics", "t", 1))
            if "batches" in train_args:
                self.assertEqual([b["board_size"] for b in metric["batches"]], [9, 13])
                self.assertEqual(metric["heads"]["value"]["full"]["count"], 12)
            self.assertEqual(metric["model_version"], saved["result"]["model_version"])
            self.assertEqual((status["result"]["task"], status["result"]["model_step"]), ("train", 1))
            self.assertTrue(saved["result"]["path"].startswith("checkpoints/state-000001-"))
            self.assertEqual(train["error"]["code"], "interrupted")
            self.assertEqual(train["result"], {"completed_steps": 1, "model_step": 1})
            self.assertEqual(quit["result"], {**saved["result"], "saved": False})
            self.assertEqual(await asyncio.wait_for(proc.wait(), 10), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
