"""模拟租期、发布中断、网盘故障与七天存档。无需真实网盘。"""

import asyncio
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from ..backup.bundle import backups, sha256
from ..experiment import DEFAULT_CONFIG, parse_config
from ..schedule import Budget, Limits, RunSummary
from ..tasks import Tasks
from .job import _monitor, training_seconds
from .sync import LIMIT, sync_once, usage


class CloudTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.drive = self.root / "drive"
        self.drive.mkdir()
        manifest = self.drive / "SHA256SUMS"
        manifest.write_bytes(b"x" * 256)
        (self.root / ".upload-id").write_text(sha256(manifest))
        (self.root / "backups").mkdir()
        (self.root / "weights").mkdir()

    def save(self, i):
        data = str(i).encode() * 4096
        name = f"backup-{10**18+i}-step-{i}-{hashlib.sha256(data).hexdigest()}.tar"
        (self.root / "backups" / name).write_bytes(data)
        (self.root / f"weights/step-{i:06}.pt").write_bytes(data[:32])
        for old in backups(self.root / "backups")[2:]:
            old.unlink()

    def test_mount_and_quota_failure_then_repair_and_rotation(self):
        self.save(1)
        with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
            sync_once(self.root, self.root / "missing")
        self.assertFalse((self.root / "missing").exists())
        with self.assertRaises(OSError):
            sync_once(self.root, self.drive, limit=4200)
        self.assertEqual(sync_once(self.root, self.drive, limit=5000), ["step-000001.pt"])
        self.assertEqual(len(backups(self.drive / "backups")), 1)
        self.assertLessEqual(usage(self.drive), 5000)
        self.save(2)
        self.assertEqual(sync_once(self.root, self.drive), [])
        published = backups(self.drive / "backups")
        self.save(3)
        with patch("xiaqi.cloud.sync.shutil.copyfileobj", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                sync_once(self.root, self.drive)
        self.assertEqual(published, backups(self.drive / "backups"))
        self.assertFalse(list(self.drive.rglob("*.part")))
        for i in range(3, 8):
            self.save(i)
            self.assertEqual(sync_once(self.root, self.drive), [])
        current = backups(self.drive / "backups")
        self.assertEqual(len(current), 2)
        self.assertEqual(len(list((self.drive / "weights").glob("*.pt"))), 7)
        current[0].write_bytes(b"broken")
        sync_once(self.root, self.drive, verify=True)
        self.assertEqual(sha256(current[0]), sha256(self.root / "backups" / current[0].name))
        self.assertEqual(LIMIT, 40_000_000_000)

    def test_shell_and_deadline(self):
        subprocess.run(["bash", "-n", "xiaqi/cloud/start.sh"], check=True)
        end = 168 * 3600
        self.assertEqual(training_seconds(end, 2 * 3600), 165 * 3600)
        self.assertEqual(training_seconds(end, end-30), 0)
        self.assertEqual(training_seconds(end, end+30), 0)

    def test_final_sync_is_required_after_early_network_failure(self):
        self.save(1)
        async def exercise():
            done = asyncio.Event()

            async def retry(root, until, final):
                if not final:
                    done.set()
                    return 1
                return 0

            with patch("xiaqi.cloud.job._sync", side_effect=retry) as job:
                self.assertEqual(await _monitor(self.root, 9_999_999_999, done), 0)
                self.assertEqual(job.await_count, 2)
            state = json.loads((self.root / "cloud-status.json").read_bytes())
            self.assertTrue(state["final"])
            self.assertEqual(state["sync"], 0)

        asyncio.run(exercise())

    def test_virtual_week_end_dedup_and_no_fixed_step_limit(self):
        async def exercise():
            clock = [0]
            budget = Budget(Limits("mixed", None, training_seconds(168*3600, 0)), 86400, 0, lambda: clock[0])
            saves = Mock(root=self.root, config=parse_config(DEFAULT_CONFIG.read_bytes(), "test"))
            saves.current.model_step = 1
            saves.current.model_version = "initial"
            saves.current.path = "dummy"
            (self.root / "dummy").touch()
            summary = RunSummary()
            tasks = Tasks(saves, budget, summary, Mock(), Mock(), Mock(drain=AsyncMock()), Mock())

            async def save(**kwargs):
                saves.current.model_version = saves.current.snapshot_id = tasks.version

            async def archive(command, **kwargs):
                return {"ok":True, "result":{"weights_only":True,"model_version":tasks.version,
                                             "model_step":summary.step}}

            saves.save = AsyncMock(side_effect=save)
            tasks.engine.request = AsyncMock(side_effect=archive)
            with patch("xiaqi.tasks.write_bundle", return_value=self.root / "fake") as bundle:
                for h in range(1, 168):
                    clock[0] = h*3600
                    summary.step = h
                    tasks.version = str(h)
                    if budget.finished():
                        break
                    await tasks.periodic()
                self.assertEqual((h, bundle.call_count), (167, 6))
                await tasks.save()
                await tasks.export()
                await tasks.backup()
                await tasks.export()
                await tasks.backup()
                self.assertEqual((bundle.call_count, tasks.engine.request.await_count), (7, 7))

        asyncio.run(exercise())
