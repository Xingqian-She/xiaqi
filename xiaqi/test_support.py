"""跨进程验收共用的临时实验、前台终端和命令行调用。"""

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
import unittest
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

from .database.store import open_database
from .experiment.checkpoints import latest
from .experiment.files import locked_experiment, read_config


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
