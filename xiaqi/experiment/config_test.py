import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from .checkpoints import Snapshot, latest, publish
from .config import parse_config, selfplay_fields
from .files import locked_experiment, read_config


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
                        path, step, "a" * 32, "b" * 32, **cfg.identity, game_id=0, plan_steps=0
                    )

                first, second = candidate(0), candidate(10)
                for invalid in (-1, 11, False):
                    with self.assertRaisesRegex(ValueError, "进度"):
                        Snapshot.check(root, cfg, {**asdict(second), "plan_steps": invalid})
                with self.assertRaisesRegex(RuntimeError, "recover"):
                    latest(root, cfg)
                publish(root, cfg, first, None)
                with (
                    patch("xiaqi.experiment.files.os.replace", side_effect=OSError("no space")),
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
            small = (Path(__file__).resolve().parents[1] / "configs" / "small.toml").read_text()
            implicit = read_config(root, new=True, source=small.replace("board_size = 9", "", 1).encode())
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
            small = Path(__file__).resolve().parents[1] / "configs" / "small.toml"
            new = read_config(root, new=True, source=small)
            self.assertEqual(new.engine_settings["training"]["batch_size"], 4)
            self.assertEqual(read_config(root, new=False), new)
            self.assertEqual(read_config(root, new=True), new)
            with self.assertRaisesRegex(ValueError, "原配置"):
                read_config(root, new=True, source=small)
            (root / "config.toml").write_bytes(small.read_bytes().replace(b"min_games = 2", b"min_games = 3"))
            with self.assertRaisesRegex(ValueError, "原实验不符"):
                read_config(root, new=False)

    def test_selfplay_fields_do_not_leak_between_sizes_and_all_overrides_bind_identity(self):
        small = Path("xiaqi/configs/small.toml").read_bytes()
        source = small.replace(b"[pool]", b"[[pools]]\nboard_size = 9") + b"""
[[pools]]
board_size = 19
target_windows = 8
min_train_windows = 4
[selfplay.by_size."9"]
parallel_games = 3
komi = 0.5
[selfplay.by_size."19"]
segment_length = 1
use_kv_cache = false
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = read_config(root, new=True, source=source)
            self.assertEqual(cfg.selfplay["parallel_games"], 3)
            self.assertEqual(cfg.selfplay_for(19)["parallel_games"], 2)
            self.assertEqual(cfg.selfplay["komi"], 0.5)
            self.assertNotIn("by_size", cfg.selfplay)
            self.assertNotIn("segment_length", cfg.selfplay)
            other = selfplay_fields(cfg.engine_settings["selfplay"], 19)
            self.assertEqual((other["board_size"], other["parallel_games"], other["segment_length"]), (19, 2, 1))
            self.assertFalse(other["use_kv_cache"])
            self.assertNotIn("inference_cache", other)
            self.assertEqual(other["komi"], 7.0)
            self.assertEqual(cfg.selfplay["inference_cache"], "branch_a")
            other["segment_length"] = 99
            self.assertEqual(read_config(root, new=False), cfg)
            (root / "config.toml").write_bytes(source.replace(b"segment_length = 1", b"segment_length = 2"))
            with self.assertRaisesRegex(ValueError, "原实验不符"):
                read_config(root, new=False)

    def test_auto_resignation_uses_the_default_sizes_effective_turns(self):
        src = Path("xiaqi/configs/small.toml").read_bytes().replace(
            b"[selfplay]", b"[selfplay]\nresign_turns = 1"
        ) + b'\nresign_policy = "auto_v1"\n[selfplay.by_size."9"]\nresign_turns = 3\n'
        self.assertEqual(parse_config(src, "test").selfplay["resign_turns"], 3)
        with self.assertRaisesRegex(ValueError, "resign_turns"):
            parse_config(src.replace(b"resign_turns = 3", b"resign_turns = 2"), "test")

    def test_pool_config_selects_the_training_size_and_binds_all_targets_to_identity(self):
        small = Path("xiaqi/configs/small.toml").read_bytes()
        extra = b"\n[[pools]]\nboard_size = 9\ntarget_windows = 3\nmin_train_windows = 2\n"
        with self.assertRaisesRegex(ValueError, "pools"):
            parse_config(small + extra, "test")
        active = small.replace(b"board_size = 9", b"board_size = 19").replace(
            b"[pool]", b"[[pools]]\nboard_size = 19"
        ).replace(b"min_train_windows = 4", b"min_train_windows = 6")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = read_config(root, new=True, source=active + extra)
            self.assertEqual(config.board_size, 19)
            self.assertEqual(config.required_windows, 6)
            self.assertEqual(config.pools[9]["target_windows"], 3)
            (root / "config.toml").write_bytes(active + extra.replace(b"target_windows = 3", b"target_windows = 4"))
            with self.assertRaisesRegex(ValueError, "原实验不符"):
                read_config(root, new=False)
