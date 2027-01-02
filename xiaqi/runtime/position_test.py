"""只用内存批次核对计划接续，不依赖 PostgreSQL、引擎或训练运行器。"""

import unittest
from dataclasses import replace
from pathlib import Path

from ..database.records import Round
from ..experiment.checkpoints import ModelState
from ..experiment.config import parse_config
from ..plan import StageKey
from .position import locate


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.config = parse_config(Path("xiaqi/configs/plan_demo.toml").read_bytes(), "example")
        self.model = ModelState(0, "first", 0, 0)
        self.turn = Round(id=2, version="first", step=0, target=2, selected=[], missing=[1],
                          board_size=9, key=StageKey(1, 1), batch=2)
        self.rounds = {(self.turn.version, self.turn.key): self.turn}

    def next_action(self):
        return locate(lambda version, key: self.rounds.get((version, key)), self.config, self.model)

    def test_partial_batch_precedes_minimum_and_old_versions_do_not_count(self):
        pos = self.next_action()
        self.assertIs(pos.pending.turn, self.turn)
        self.assertIn("已采 3 盘", pos.description)
        self.rounds["first", self.turn.key] = replace(self.turn, missing=[])
        self.assertEqual(self.next_action().pending.board_size, 19)
        self.model = replace(self.model, model_version="other")
        self.assertEqual(self.next_action().pending.board_size, 9)
        self.assertIsNone(self.next_action().pending.turn)

    def test_finish_the_underfilled_batch_even_before_retrying_training(self):
        self.model = replace(self.model, model_step=1, plan_steps=1)
        self.assertIsNone(self.next_action().pending)
        key = StageKey(1, 3, 2)
        turn = replace(self.turn, key=key, step=1, board_size=19)
        self.rounds["first", key] = turn
        self.assertEqual(self.next_action().pending.turn, turn)
        self.rounds["first", key] = replace(turn, missing=[])
        self.assertIsNone(self.next_action().pending)

    def test_mismatched_round_is_not_a_valid_resume_position(self):
        for changes in (dict(version="other"), dict(key=None), dict(step=1), dict(board_size=19), dict(target=3)):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                locate(lambda version, key: replace(self.turn, **changes), self.config, self.model)
