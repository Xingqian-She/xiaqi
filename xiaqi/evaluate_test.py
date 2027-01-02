"""留出实验与训练实验的边界，使用独立的临时数据库。"""

import asyncio
import os
from pathlib import Path
from unittest.mock import patch

from .database.fixtures import TWO_PASSES
from .database.store import open_database
from .evaluate import evaluate
from .experiment.files import locked_experiment
from .match import match
from .test_support import ExperimentCase


class EvaluationTest(ExperimentCase):
    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs))
        env.start()
        self.addCleanup(env.stop)

    def test_same_seed_repeated_games_cannot_be_reported_as_holdout(self):
        for name, args in (("go", ["mixed", "--steps", "1"]), ("other", ["collect", "--games", "2"])):
            self.run_cli("new", name, "--config", "xiaqi/configs/small.toml", "--mode", *args)
        with self.assertRaisesRegex(ValueError, "重叠"):
            asyncio.run(evaluate("go", "other", 2))
        report = asyncio.run(evaluate("go", "other", 2, diagnostic=True))
        self.assertEqual(report["mode"], "diagnostic")
        self.assertEqual(report["roots"], 12)
        self.assertEqual(report["game_ids"], [2, 1])
        self.assertEqual(report["source"]["selfplay_seed"], 42)
        self.assertEqual(report["model"]["snapshot_id"], self.snapshot.snapshot_id)
        self.assertEqual(set(report["model"]["overlap"]), {1, 2})
        self.assertTrue(report["model"]["same_selfplay_seed"])

    def test_actions_match_despite_different_visit_counts_and_identity_survives_rename(self):
        self.create()
        self.seed(TWO_PASSES)
        self.run_cli("new", "other", "--config", "xiaqi/configs/small.toml", "--init-only")
        with locked_experiment("other") as exp, open_database(exp) as store:
            store.append_game(dict(TWO_PASSES, record_text="81 81:10\n81"))
        with self.assertRaisesRegex(ValueError, "重叠"):
            asyncio.run(evaluate("go", "other", 1))
        # 在临时目录以别名访问同一实验，目录名不能证明身份独立。
        (self.runs / "alias").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "身份"):
            asyncio.run(evaluate("alias", "go", 1))

    def test_same_board_different_komi_is_only_a_diagnostic(self):
        self.create()
        source = Path("xiaqi/configs/small.toml").read_text()
        path = self.runs / "draw.toml"
        path.write_text(source.replace("komi = 7.0", "komi = 0")
                        .replace("seed = 42", "seed = 42\nselfplay_seed = 43"))
        self.run_cli("new", "other", "--config", str(path), "--init-only")
        with locked_experiment("other") as exp, open_database(exp) as store:
            store.append_game(dict(TWO_PASSES, komi=0, black_result=0))
        with self.assertRaisesRegex(ValueError, "规则"):
            asyncio.run(evaluate("go", "other", 1))
        report = asyncio.run(evaluate("go", "other", 1, diagnostic=True))
        self.assertEqual(report["model"]["rule_conflicts"], [9])
        self.assertFalse(report["model"]["same_selfplay_seed"])
        self.assertEqual(report["source"]["rules"]["9"]["komi"], 0)
        self.assertEqual(report["roots"], 2)
        self.run_cli("new", "right", "--config", "xiaqi/configs/small.toml", "--init-only")
        with self.assertRaisesRegex(ValueError, "贴目"):
            asyncio.run(match("go", "right", "other", pairs=1, plies=1, budget=2, diagnostic=True))

    def test_match_requires_a_move_beyond_the_opening_and_uses_only_recent_candidates(self):
        self.create()
        # 更早的一盘有第 3 手，最近四盘刚好两手。取一对两手开局时必须报告不足。
        longer = dict(TWO_PASSES, move_count=3, record_text="40\n81\n81", black_result=1)
        self.seed(longer, *([TWO_PASSES] * 4))
        with self.assertRaisesRegex(ValueError, "互异开局不足"):
            asyncio.run(match("left", "right", "go", pairs=1, plies=2, budget=2))
