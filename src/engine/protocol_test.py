"""针对真实小模型子进程检查 JSONL 回执、状态与步边界。"""

import asyncio
import json
import os
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path

from xiaqi.benchmark import probe_roots
from xiaqi.database.store_test import TWO_PASSES
from xiaqi.engine_client import open_engine


def settings(minimum=4):
    with Path("xiaqi/configs/small.toml").open("rb") as stream:
        value = tomllib.load(stream)
    value.pop("run")
    value["pool"]["min_train_windows"] = minimum
    return value


def game(id):
    return {**TWO_PASSES, "game_id": id}


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.messages = []

    def engine(self, minimum=4):
        return open_engine(self.root, settings(minimum), lambda d, m: self.messages.append((d, m)))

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
            add = (await engine.request("add_games", games=games))["result"]
            for step, target in enumerate(("cpu", "disk"), 1):
                self.assertEqual((await engine.request("train", steps=1))["result"]["model_step"], step)
                unload = (await engine.request("unload_optimizer", target=target))["result"]
                self.assertEqual(unload["model_step"], step)
                self.assertEqual((await engine.request("status"))["result"]["pool"], add["status"])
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
            self.assertEqual(status["last_checkpoint"], saved)
            self.assertEqual((await engine.request("save_and_quit"))["result"], {**saved, "saved": False})
        async with self.engine() as engine:
            await engine.request("load_checkpoint", path=saved["path"], mode="weights")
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

    async def test_input_errors_busy_and_controls_during_backward(self):
        proc = await asyncio.create_subprocess_exec(
            os.environ["XIAQI_TEST_DRIVER"], str(self.root), json.dumps(settings()),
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
            send("a", "add_games", games=[game(1), game(2)])
            self.assertTrue((await read())["ok"])
            send("a", "status")
            self.assertIsNone((await read())["request_id"])
            send("t", "train", steps=3)
            self.assertEqual(await asyncio.wait_for(proc.stderr.readline(), 20), b"backward_started 1\n")
            send("b", "unload_replay_buffer")
            self.assertEqual((await read())["error"]["code"], "busy")
            send("s", "status")
            send("p", "save")
            send("q", "save_and_quit")
            metric, status, saved, train, quit = [await read() for _ in range(5)]
            self.assertEqual((metric["event"], metric["request_id"], metric["model_step"]), ("train_metrics", "t", 1))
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
