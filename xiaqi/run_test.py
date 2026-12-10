"""从公开 CLI 验收真实数据库、前台终端中断和跨进程恢复。"""

import asyncio
import fcntl
import json
import os
import pty
import queue
import shutil
import subprocess
import sys
import tempfile
import termios
import threading
import unittest
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

from .database import open_database
from .database.store_test import TWO_PASSES
from .engine_client import open_engine
from .experiment import locked_experiment, read_config
from .run import refill_from_database


@contextmanager
def foreground(args, env):
    """stdin 接到实际控制终端，向 master 写 Ctrl+C 将由行规程给前台进程组发送 SIGINT。"""
    master, slave = pty.openpty()

    def acquire_terminal():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(args, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=acquire_terminal, text=True, encoding="utf-8")
    os.close(slave)
    lines = queue.Queue()

    def collect():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()

    def wait_line(needle):
        seen = []
        while True:
            line = lines.get(timeout=35)
            if line is None:
                raise AssertionError(f"未等到 {needle}：{''.join(seen)}")
            seen.append(line)
            if needle in line:
                return line

    try:
        yield proc, master, wait_line
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)
        reader.join(timeout=5)
        proc.stdout.close()


class ExperimentCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runs = Path(directory.name)
        self.runs.chmod(0o755)
        self.root = self.runs / "go"
        self.env = {**os.environ, "XIAQI_RUNS_DIR": str(self.runs), "OMP_NUM_THREADS": "1"}
        self.cli = [sys.executable, "-m", "xiaqi"]

    def run_cli(self, *args, ok=True):
        result = subprocess.run([*self.cli, *args], capture_output=True, text=True, env=self.env, timeout=90)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result.stdout + result.stderr

    def create(self):
        output = self.run_cli("new", "go", "--config", "xiaqi/configs/small.toml")
        self.assertIn("还缺 4 个起点", output)
        self.assertTrue((self.root / "checkpoints/step-000000.pt").is_file())

    def seed(self, *games):
        with locked_experiment("go", runs=self.runs) as experiment, open_database(experiment) as store:
            return [store.append_game(game) for game in games]

    def last_run(self):
        records = [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines()]
        runs = [list(group) for _, group in groupby(records, key=lambda r: r["run_id"])]
        return runs[-1]


class RunTest(ExperimentCase):
    def test_terminal_interrupt_at_123_and_reopen_at_124(self):
        self.create()
        ids = self.seed(TWO_PASSES, TWO_PASSES)
        self.run_cli("resume", "go", "--steps", "120")
        sends = [m for m in self.last_run() if m["kind"] == "send" and m["command"] == "train"]
        self.assertEqual([m["steps"] for m in sends], [60, 60])
        for step in (0, 60, 120):
            self.assertTrue((self.root / f"checkpoints/step-{step:06}.pt").is_file())
        env = {**self.env, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"], "XIAQI_TEST_PAUSE_STEP": "123"}
        args = [*self.cli, "resume", "go", "--checkpoint", "checkpoints/step-000120.pt", "--steps", "6"]
        with foreground(args, env) as (proc, master, wait_line):
            wait_line("backward_started 123")
            self.assertIn("实验已有写入者", self.run_cli("resume", "go", ok=False))
            os.write(master, b"\x03")
            self.assertEqual(proc.wait(timeout=35), 0)
        records = self.last_run()
        replies = [m for m in records if m["kind"] == "receive"]
        self.assertEqual([m["model_step"] for m in replies if m.get("event") == "train_metrics"], [121, 122, 123])
        metric, train, quit = replies[-3:]
        self.assertEqual(metric["request_id"], train["request_id"])
        self.assertNotEqual(train["request_id"], quit["request_id"])
        self.assertEqual(train["error"]["code"], "interrupted")
        self.assertEqual(train["result"], {"model_step": 123, "completed_steps": 3})
        self.assertEqual(quit["result"], {"model_step": 123, "saved": True, "path": "checkpoints/step-000123.pt"})
        self.assertIsNone(replies[1]["result"]["last_checkpoint"])
        self.assertEqual([m["path"] for m in records if m["kind"] == "loaded"], ["checkpoints/step-000120.pt"])
        self.run_cli("resume", "go", "--steps", "1")
        records = self.last_run()
        self.assertEqual([m["model_step"] for m in records if m.get("event") == "train_metrics"], [124])
        imports = [m["result"] for m in records if "accepted" in m.get("result", {})]
        self.assertEqual(imports[0]["accepted"], list(reversed(ids)))
        self.assertTrue((self.root / "checkpoints/step-000124.pt").is_file())

    def test_failed_save_reports_loaded_path_and_interactive_retry_keeps_update(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        obstacle = self.root / "checkpoints/step-000001.pt"
        obstacle.mkdir()
        report = self.run_cli("resume", "go", "--steps", "1", ok=False)
        self.assertIn("最近恢复点：checkpoints/step-000000.pt", report)
        with foreground([*self.cli, "resume", "go", "--steps", "1"], self.env) as (proc, master, wait_line):
            wait_line("修复后按回车重试")
            obstacle.rmdir()
            os.write(master, b"\n")
            self.assertEqual(proc.wait(timeout=35), 0)
        self.assertTrue(obstacle.is_file())
        replies = [m for m in self.last_run() if m["kind"] == "receive"]
        self.assertEqual(replies[-2]["error"]["code"], "save_failed")
        self.assertIsNone(replies[-2]["error"]["last_checkpoint"])
        self.assertEqual(replies[-1]["result"]["model_step"], 1)
        self.assertTrue(replies[-1]["result"]["saved"])

    def test_bad_inputs_leave_original_checkpoint_and_database(self):
        self.create()
        data = self.root / "postgresql"
        moved = self.root / "original"
        data.rename(moved)
        self.assertIn(str(data), self.run_cli("resume", "go", ok=False))
        self.assertFalse(data.exists())
        moved.rename(data)
        original = self.root / "checkpoints/step-000000.pt"
        wrong = self.root / "checkpoints/step-000130.pt"
        shutil.copyfile(original, wrong)
        self.assertIn("内步数为 0", self.run_cli("resume", "go", ok=False))
        wrong.write_bytes(b"damaged")
        self.assertIn(str(wrong), self.run_cli("resume", "go", ok=False))
        self.assertIn("最新步 130", self.run_cli("resume", "go", "--checkpoint", str(original), ok=False))
        wrong.unlink()
        ids = self.seed(TWO_PASSES, {**TWO_PASSES, "record_text": "81\n81 81:0"})
        self.assertIn("复盘被拒绝", self.run_cli("resume", "go", ok=False))
        rows = [m["result"] for m in self.last_run() if "accepted" in m.get("result", {})]
        self.assertEqual(rows[0]["accepted"], ids[:1])
        self.assertEqual(rows[0]["rejected"][0]["game_id"], ids[1])
        self.assertFalse(any(m.get("command") == "train" for m in self.last_run()))

    def test_killed_scheduler_reopens_committed_games_and_latest_complete_file(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        obstacle = self.root / "checkpoints/step-000001.pt"
        obstacle.mkdir()
        with foreground([*self.cli, "resume", "go", "--steps", "1"], self.env) as (proc, _, wait_line):
            wait_line("修复后按回车重试")
            proc.kill()
            proc.wait(timeout=10)
        self.assertFalse((self.root / "postgresql/postmaster.pid").exists())
        obstacle.rmdir()
        self.run_cli("resume", "go", "--steps", "1")
        records = self.last_run()
        self.assertEqual([m["model_step"] for m in records if m["kind"] == "loaded"], [0])
        self.assertEqual([m["model_step"] for m in records if m.get("event") == "train_metrics"], [1])
        self.assertTrue(obstacle.is_file())

    def test_prepared_database_new_and_refill_after_unload(self):
        with locked_experiment("go", new=True, runs=self.runs) as experiment, open_database(experiment, create=True) as store:
            toml = Path("xiaqi/configs/small.toml").read_text().replace("save_interval = 60", "save_interval = 3")
            (experiment.root / "config.toml").write_text(toml)
            ids = [store.append_game(TWO_PASSES) for _ in range(4)]
        self.run_cli("new", "go", "--steps", "2")
        self.run_cli("resume", "go", "--steps", "3")
        sends = [m for m in self.last_run() if m["kind"] == "send"]
        self.assertEqual([m["steps"] for m in sends if m["command"] == "train"], [1, 2])
        self.assertEqual([m["game_ids"] for m in sends if m["command"] == "add_games"], [ids[3:1:-1], ids[1::-1]])
        with locked_experiment("go", runs=self.runs) as experiment, open_database(experiment) as store:
            config = read_config(experiment.root, new=False)

            async def exercise():
                async with open_engine(experiment.root, config.engine_settings, lambda *_: None,
                                       writer_fd=experiment.writer_fd) as engine:
                    await engine.request("load_checkpoint", path="checkpoints/step-000005.pt")
                    await refill_from_database(engine, store, config)
                    await engine.request("train", steps=1)
                    emptied = await engine.request("unload_replay_buffer")
                    self.assertEqual(emptied["result"]["window_count"], 0)
                    await refill_from_database(engine, store, config)
                    state = (await engine.request("status"))["result"]
                    self.assertEqual((state["model_step"], state["pool"]["window_count"]), (6, 8))
                    self.assertEqual((await engine.request("train", steps=1))["result"]["model_step"], 7)
                    self.assertTrue((await engine.request("save_and_quit"))["result"]["saved"])

            asyncio.run(exercise())
