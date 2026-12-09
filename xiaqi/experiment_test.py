import tempfile
import unittest
from pathlib import Path

from .experiment import locked_experiment, read_config, select_checkpoint


class ExperimentTest(unittest.TestCase):
    def test_lock_and_numeric_selection_before_starting_database(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            with locked_experiment("九路", runs=runs, new=True) as experiment:
                root = experiment.root
                with self.assertRaisesRegex(RuntimeError, "写入者"):
                    with locked_experiment("九路", runs=runs):
                        self.fail("second writer acquired lock")
                self.assertIsNone(select_checkpoint(root, new=True))
                with self.assertRaisesRegex(FileNotFoundError, "checkpoints"):
                    select_checkpoint(root, new=False)
                folder = root / "checkpoints"
                folder.mkdir()
                for name in ("step-99.pt", "step-100.pt", "step-999.pt.tmp", "latest.pt"):
                    (folder / name).touch()
                latest = (Path("checkpoints/step-100.pt"), 100)
                self.assertEqual(select_checkpoint(root, new=False), latest)
                self.assertEqual(select_checkpoint(root, new=False, explicit=root / latest[0]), latest)
                with self.assertRaisesRegex(ValueError, "resume"):
                    select_checkpoint(root, new=True)
                with self.assertRaisesRegex(ValueError, "最新步 100"):
                    select_checkpoint(root, new=False, explicit=folder / "step-99.pt")
                other = runs / "step-150.pt"
                other.touch()
                with self.assertRaisesRegex(ValueError, "150.pt"):
                    select_checkpoint(root, new=False, explicit=other)
                (folder / other.name).symlink_to(other)
                with self.assertRaisesRegex(ValueError, "越出"):
                    select_checkpoint(root, new=False)
            with locked_experiment("九路", runs=runs) as reopened:
                self.assertEqual(reopened.root, root)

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
