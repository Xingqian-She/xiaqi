import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .checkpoints import Snapshot, latest, publish
from .experiment import locked_experiment, read_config


class ExperimentTest(unittest.TestCase):
    def test_lock_and_atomic_publication_before_starting_database(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            with locked_experiment("九路", runs=runs, new=True) as experiment:
                root = experiment.root
                with self.assertRaisesRegex(RuntimeError, "写入者"):
                    with locked_experiment("九路", runs=runs):
                        self.fail("second writer acquired lock")
                cfg = read_config(root, new=True)
                folder = root / "checkpoints"
                folder.mkdir()

                def candidate(step):
                    path = f"checkpoints/state-{step:06}-{'0' * 32}.pt"
                    (root / path).touch()
                    return Snapshot(
                        path, step, "a" * 32, "b" * 32, **cfg.identity, game_id=0, round_id=0, remaining=0
                    )

                first, second = candidate(0), candidate(10)
                with self.assertRaisesRegex(RuntimeError, "recover"):
                    latest(root, cfg)
                publish(root, cfg, first, None)
                with (
                    patch("xiaqi.experiment.os.replace", side_effect=OSError("no space")),
                    self.assertRaises(OSError),
                ):
                    publish(root, cfg, second, first)
                self.assertEqual(latest(root, cfg), first)
                self.assertFalse(list(folder.glob(".pending-*")))
                publish(root, cfg, second, first)
                self.assertFalse((root / first.path).exists())
                self.assertEqual(latest(root, cfg), second)
                (root / second.path).unlink()
                candidate(9)
                with self.assertRaisesRegex(RuntimeError, "recover"):
                    latest(root, cfg)
                (root / second.path).symlink_to(root / candidate(11).path)
                with self.assertRaises(RuntimeError):
                    latest(root, cfg)
            with locked_experiment("九路", runs=runs) as reopened:
                self.assertEqual(reopened.root, root)

    def test_board_size_defaults_to_nine_and_cannot_change_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            small = (Path(__file__).with_name("configs") / "small.toml").read_text()
            implicit = read_config(root, new=True, source=small.replace("board_size = 9", "").encode())
            self.assertEqual(implicit.board_size, 9)
            config = root / "config.toml"
            config.write_text(small)
            self.assertEqual(read_config(root, new=False), implicit)
            config.write_text(small.replace("board_size = 9", "board_size = 13"))
            with self.assertRaisesRegex(ValueError, "原实验不符"):
                read_config(root, new=False)

    def test_config_is_installed_once_and_resume_uses_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            small = Path(__file__).with_name("configs") / "small.toml"
            new = read_config(root, new=True, source=small)
            self.assertEqual(new.engine_settings["training"]["batch_size"], 4)
            self.assertEqual(read_config(root, new=False), new)
            self.assertEqual(read_config(root, new=True), new)
            with self.assertRaisesRegex(ValueError, "原配置"):
                read_config(root, new=True, source=small)
