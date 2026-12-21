"""从公开 CLI 验收真实数据库、前台终端中断和跨进程恢复。"""

import asyncio
import fcntl
import json
import os
import pty
import queue
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

from .checkpoints import latest
from .database import open_database
from .database.store_test import TWO_PASSES
from .engine_client import open_engine
from .experiment import locked_experiment, read_config
from .pool import refill_from_database
from .run import run_experiment
from .schedule import Budget


@contextmanager
def foreground(args, env):
    """stdin 接到实际控制终端，向 master 写 Ctrl+C 将由行规程给前台进程组发送 SIGINT。"""
    master, slave = pty.openpty()

    def acquire_terminal():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    proc = subprocess.Popen(
        args,
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=acquire_terminal,
        text=True,
        encoding="utf-8",
    )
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

    @property
    def snapshot(self):
        return latest(self.root, read_config(self.root, new=False))

    def create(self):
        self.run_cli("new", "go", "--config", "xiaqi/configs/small.toml", "--init-only")
        self.assertEqual(self.snapshot.model_step, 0)
        self.assertTrue((self.root / "weights/step-000000.pt").is_file())

    def seed(self, *games):
        with locked_experiment("go", runs=self.runs) as experiment, open_database(experiment) as store:
            return [store.append_game(game) for game in games]

    def last_run(self):
        records = [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines()]
        runs = [list(group) for _, group in groupby(records, key=lambda r: r["run_id"])]
        return runs[-1]


class RunTest(ExperimentCase):
    def interrupt_env(self, step):
        return {**self.env, "XIAQI_ENGINE": os.environ["XIAQI_TEST_DRIVER"], "XIAQI_TEST_PAUSE_STEP": str(step)}

    def test_terminal_interrupt_after_backward_and_resume_next_update(self):
        self.create()
        ids = self.seed(TWO_PASSES, TWO_PASSES)
        self.run_cli("resume", "go", "--steps", "2")
        source = self.snapshot
        args = [*self.cli, "resume", "go", "--steps", "6"]
        with foreground(args, self.interrupt_env(3)) as (proc, master, wait_line):
            wait_line("backward_started 3")
            self.assertIn("实验已有写入者", self.run_cli("resume", "go", ok=False))
            os.write(master, b"\x03")
            wait_line("前台 Ctrl+C")
            self.assertEqual(proc.wait(timeout=35), 0)
        records = self.last_run()
        replies = [m for m in records if m["kind"] == "receive"]
        self.assertEqual([m["model_step"] for m in replies if m.get("event") == "train_metrics"], [3])
        self.assertEqual([m["path"] for m in records if m["kind"] == "loaded"], [source.path])
        self.assertEqual(
            [m["command"] for m in records if m["kind"] == "send"][-3:], ["train", "stop_task", "save_and_quit"]
        )
        self.assertEqual(replies[-1]["result"]["path"], self.snapshot.path)
        self.assertEqual(self.snapshot.model_step, 3)
        self.run_cli("resume", "go", "--steps", "1")
        imports = [m["result"] for m in self.last_run() if "accepted" in m.get("result", {})]
        self.assertEqual(imports[0]["accepted"], list(reversed(ids)))
        self.assertEqual(self.snapshot.model_step, 4)
        self.assertEqual(len(list(self.root.glob("checkpoints/*.pt"))), 1)

    def test_failed_save_reports_loaded_path_and_interactive_retry_keeps_update(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        previous = self.snapshot
        obstacle = self.root / "checkpoints"
        with foreground([*self.cli, "resume", "go", "--steps", "1"], self.interrupt_env(1)) as (
            proc,
            master,
            wait,
        ):
            wait("backward_started 1")
            obstacle.rename(self.root / "hold")
            obstacle.touch()
            os.write(master, b"\x03")
            self.assertIn(previous.path, wait("修复后按回车重试"))
            obstacle.unlink()
            (self.root / "hold").rename(obstacle)
            os.write(master, b"\n")
            self.assertEqual(proc.wait(timeout=35), 0)
        replies = [m for m in self.last_run() if m["kind"] == "receive"]
        self.assertEqual(replies[-2]["error"]["code"], "save_failed")
        self.assertEqual(replies[-2]["error"]["last_checkpoint"]["path"], previous.path)
        self.assertTrue(replies[-1]["result"]["saved"])
        self.assertEqual(self.snapshot.model_step, 1)

    def test_bad_inputs_leave_original_checkpoint_and_database(self):
        self.create()
        self.assertIn("非空", self.run_cli("new", "go", "--init-only", ok=False))
        data = self.root / "postgresql"
        moved = self.root / "original"
        data.rename(moved)
        self.assertIn(str(data), self.run_cli("resume", "go", ok=False))
        self.assertFalse(data.exists())
        moved.rename(data)
        info = self.snapshot
        original = self.root / info.path
        backup = original.read_bytes()
        for blob in (b"damaged", backup[:-10], backup[:-1] + bytes([backup[-1] ^ 255])):
            original.write_bytes(blob)
            self.run_cli("resume", "go", ok=False)
            self.assertEqual(self.snapshot, info)
        original.write_bytes(backup)
        index = self.root / "checkpoints/latest.json"
        index.write_text("{")
        self.assertIn("recover", self.run_cli("resume", "go", ok=False))
        self.assertIn(info.path, self.run_cli("inspect", "go"))
        self.run_cli("recover", "go", "--snapshot", "weights/step-000000.pt", ok=False)
        self.run_cli("recover", "go", "--snapshot", info.path)
        self.assertEqual(self.snapshot, info)
        ids = self.seed(TWO_PASSES, {**TWO_PASSES, "record_text": "81\n81 81:0"})
        self.assertIn("复盘被拒绝", self.run_cli("resume", "go", ok=False))
        rows = [m["result"] for m in self.last_run() if "accepted" in m.get("result", {})]
        self.assertEqual(rows[0]["accepted"], ids[:1])
        self.assertEqual(rows[0]["rejected"][0]["game_id"], ids[1])
        self.assertFalse(any(m.get("command") == "train" for m in self.last_run()))

    def test_reject_file_or_database_from_another_experiment_with_same_config(self):
        self.create()
        original = self.snapshot
        self.run_cli("new", "other", "--config", "xiaqi/configs/small.toml", "--init-only")
        other = self.runs / "other"
        foreign = latest(other, read_config(other, new=False))
        file = self.root / original.path
        saved = file.read_bytes()
        file.write_bytes((other / foreign.path).read_bytes())
        self.assertIn("mismatch", self.run_cli("doctor", "go", "--verify", ok=False))
        file.write_bytes(saved)
        (self.root / "postgresql").rename(self.runs / "hold")
        (other / "postgresql").rename(self.root / "postgresql")
        self.assertIn("身份", self.run_cli("resume", "go", "--steps", "1", ok=False))
        self.assertEqual(self.snapshot, original)

    def test_killed_scheduler_uses_published_state_and_releases_lock(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        obstacle = self.root / "checkpoints"
        with foreground([*self.cli, "resume", "go", "--steps", "2"], self.interrupt_env(1)) as (proc, fd, wait):
            wait("backward_started 1")
            obstacle.rename(self.root / "hold")
            obstacle.touch()
            os.write(fd, b"\x03")
            wait("修复后按回车重试")
            proc.kill()
            proc.wait(timeout=10)
        obstacle.unlink()
        (self.root / "hold").rename(obstacle)
        self.assertEqual(self.snapshot.model_step, 0)
        # 引擎和关库进程仍持有写锁，在其安全退出后重试。
        for _ in range(100):
            try:
                with locked_experiment("go", runs=self.runs):
                    break
            except RuntimeError:
                time.sleep(0.1)
        self.assertFalse((self.root / "postgresql/postmaster.pid").exists())
        self.run_cli("resume", "go", "--steps", "1")
        self.assertEqual(self.snapshot.model_step, 1)

    def test_resume_mixed_quota_archive_and_offline_verification(self):
        config = self.runs / "tiny.toml"
        config.write_text(
            Path("xiaqi/configs/small.toml")
            .read_text()
            .replace("archive_interval_steps = 100", "archive_interval_steps = 2")
        )
        self.run_cli("new", "go", "--config", str(config), "--mode", "mixed", "--steps", "1")
        self.assertEqual(self.snapshot.plan_steps, 1)
        self.run_cli("resume", "go", "--mode", "mixed", "--steps", "1", "--duration", "1h")
        self.assertFalse(any(m.get("command") == "selfplay" for m in self.last_run()))
        self.assertEqual((self.snapshot.plan_steps, self.snapshot.model_step), (2, 2))
        (self.root / "weights/step-000002.pt").rename(self.runs / "archived.pt")
        self.run_cli("resume", "go", "--mode", "collect", "--games", "1")
        self.run_cli("doctor", "go", "--verify")
        self.run_cli("export", "go")
        archive = self.root / "weights/step-000002.pt"
        before = archive.read_bytes()
        saved = self.snapshot
        self.run_cli("export", "go")
        self.assertEqual(archive.read_bytes(), before)
        self.assertEqual(list(archive.parent.glob("step-000002*.pt")), [archive])
        self.assertEqual(self.snapshot, saved)
        self.run_cli("resume", "go", "--mode", "mixed", "--steps", "1")
        self.assertEqual(self.snapshot.model_step, 3)

    def test_periodic_publish_at_deadline_reuses_file_on_exit(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)

        def expire_on_publication(budget):
            budget.request_stop("达到运行时长")

        with (
            patch.object(Budget, "saving_in", lambda _, dirty: 0 if dirty else None),
            patch.object(Budget, "saved", expire_on_publication),
        ):
            state = asyncio.run(run_experiment("go", new=False, runs=self.runs, steps=3, duration=100))
        self.assertEqual(state.model.model_step, 1)
        self.assertEqual(state.model, self.snapshot.state)
        log = self.last_run()
        replies = [r["result"] for r in log if r["kind"] == "receive" and "snapshot_id" in r.get("result", {})]
        loaded, periodic, final = replies
        self.assertNotEqual(loaded["path"], periodic["path"])
        self.assertEqual(final, dict(periodic, saved=False))
        self.assertEqual(final["path"], self.snapshot.path)
        self.assertEqual(len(list(self.root.glob("checkpoints/*.pt"))), 1)

    def test_full_event_disk_and_tensorboard_failure_do_not_discard_update(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        (self.root / "events.jsonl").unlink()
        (self.root / "events.jsonl").symlink_to("/dev/full")
        (self.root / "tensorboard").touch()
        output = self.run_cli("resume", "go", "--steps", "2")
        self.assertIn("事件日志已停用", output)
        self.assertIn("TensorBoard 降级", output)
        self.assertEqual(self.snapshot.model_step, 2)
        self.run_cli("doctor", "go", "--verify")

    def test_duration_interrupts_one_update_and_ignores_configured_steps(self):
        self.create()
        self.seed(TWO_PASSES, TWO_PASSES)
        with foreground([*self.cli, "resume", "go", "--duration", "5s"], self.interrupt_env(1)) as (
            proc,
            _,
            wait,
        ):
            wait("backward_started 1")
            wait("达到运行时长")
            self.assertEqual(proc.wait(timeout=35), 0)
        self.assertEqual(self.snapshot.model_step, 1)
        self.assertEqual(sum(m.get("command") == "stop_task" for m in self.last_run()), 1)

    def test_refill_after_unload(self):
        self.create()
        ids = self.seed(*[TWO_PASSES] * 4)
        self.run_cli("resume", "go", "--steps", "5")
        sends = [m for m in self.last_run() if m["kind"] == "send"]
        self.assertEqual(
            [m["game_ids"] for m in sends if m["command"] == "add_games"], [ids[3:1:-1], ids[1::-1]]
        )
        with locked_experiment("go", runs=self.runs) as experiment, open_database(experiment) as store:
            config = read_config(experiment.root, new=False)

            async def exercise():
                async with open_engine(
                    experiment.root, config.engine_settings, lambda *_: None, writer_fd=experiment.writer_fd
                ) as engine:
                    await engine.request("load_checkpoint", path=self.snapshot.path)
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
