"""真实引擎、独立 PostgreSQL 与备份文件的往返测试。"""

import asyncio
import json
import os
import subprocess
import tarfile
from pathlib import Path
from unittest.mock import patch

from ..database import open_database
from ..cloud.prepare import prepare
from ..cloud.sync import sync_once
from ..experiment import locked_experiment
from ..run_test import ExperimentCase
from .bundle import backups, sha256, unpack, write_bundle
from .transfer import pack


class BackupTest(ExperimentCase):
    def test_snapshot_weights_pack_restore_and_resume(self):
        cfg = self.runs / "small.toml"
        cfg.write_text(Path("xiaqi/configs/small.toml").read_text()
                       .replace("games_per_round = 2", "games_per_round = 10")
                       .replace("archive_interval_steps = 100", "archive_interval_steps = 0")
                       + '\narchive_on_checkpoint=true\nresign_policy="auto_v1"\n')
        self.run_cli("new", "go", "--config", str(cfg), "--mode", "mixed", "--steps", "1")
        first, = backups(self.root / "backups")
        self.assertEqual(self.snapshot.remaining, 1)
        with patch.dict(os.environ, self.env):
            folder = asyncio.run(pack("go", self.runs / "upload"))
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, check=True)
        with tarfile.open(folder / "source.tar") as archive:
            names = archive.getnames()
            self.assertIn("src/engine/session.cpp", names)
            self.assertIn("xiaqi/cloud/start.sh", names)
            self.assertFalse(any(n.startswith(("runs/", ".git/", "build/")) or "__pycache__" in n for n in names))
        seed, = backups(folder)
        for i, bundle in enumerate((first, seed)):
            name = f"copy-{i}"
            self.run_cli("restore", name, "--from", str(bundle))
            other = self.runs / name
            self.assertEqual(json.loads((other / "checkpoints/latest.json").read_bytes())["snapshot_id"],
                             self.snapshot.snapshot_id)
            self.assertEqual((other / "weights/step-000000.pt").is_file(), bundle == seed)
            self.assertFalse((other / "database.dump").exists())
            self.run_cli("resume", name, "--mode", "mixed", "--steps", "1")
            self.assertEqual(json.loads((other / "checkpoints/latest.json").read_bytes())["model_step"], 2)
            with locked_experiment(name, runs=self.runs) as exp, open_database(exp) as store:
                self.assertEqual(store.latest_game_id(), 10)
                turn = store.new_round("test", 2, 10, [], True)
                self.assertEqual(store.resignation(turn, auto=True).rounds, 1)
        self.run_cli("restore", "go", "--from", str(first), ok=False)
        self.assertEqual(self.snapshot.model_step, 1)
        self.run_cli("resume", "go", "--mode", "collect", "--games", "3")
        self.assertEqual(len(list((self.root / "weights").glob("step-000001*.pt"))), 1)
        self.run_cli("resume", "go", "--steps", "1", "--mode", "mixed")
        self.assertFalse(first.exists())
        self.assertEqual(len(backups(self.root / "backups")), 2)
        self.assertEqual(len(list((self.root / "weights").glob("*.pt"))), 3)
        package = sha256(folder / "SHA256SUMS")
        with patch.dict(os.environ, self.env):
            # SSD 已经比上传包新，必须原地复用。另一空目录应从同步后的最新备份恢复。
            asyncio.run(prepare("go", package, folder))
            self.assertEqual(sync_once(self.root, folder), [])
            asyncio.run(prepare("other", package, folder))
            current = json.loads((self.runs / "other/checkpoints/latest.json").read_bytes())
            self.assertEqual(current["snapshot_id"], self.snapshot.snapshot_id)
            with self.assertRaisesRegex(RuntimeError, "上传包"):
                asyncio.run(prepare("go", "0" * 64, folder))

    def test_bad_backup_and_corrupt_file_do_not_publish(self):
        self.create()
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            bundle = write_bundle(self.root, self.snapshot, store.dumper())
            with patch("xiaqi.backup.bundle.sha256", return_value="damaged"), self.assertRaises(OSError):
                write_bundle(self.root, self.snapshot, store.dumper())
        self.assertEqual(backups(self.root / "backups"), [bundle])
        with bundle.open("r+b") as f:
            f.write(b"broken")
        self.run_cli("restore", "bad", "--from", str(bundle), ok=False)
        self.assertFalse((self.runs / "bad").exists())
        tmp = self.runs / "bad.tar"
        with tarfile.open(tmp, "w") as tar:
            tar.addfile(tarfile.TarInfo("../escape"))
        path = tmp.rename(self.runs / f"backup-1000000000000000000-step-0-{sha256(tmp)}.tar")
        with self.assertRaisesRegex(ValueError, "非法恢复"):
            unpack(path, self.root)
        self.assertFalse((self.runs / "escape").exists())
