"""固定计划的定位、参数边界与实验身份。只用标准库即可运行。"""

import unittest
from pathlib import Path

from .experiment.config import parse_config
from .plan import Collect, StageKey, Train, parse_plan
from .runtime.budget import Limits


class PlanTest(unittest.TestCase):
    def test_collect_at_end_survives_wrap_and_large_progress(self):
        nine = dict(kind="collect", board_size=9, min_games=3)
        train = dict(kind="train", steps=2, batches=[dict(board_size=9, batch_size=4, mini_batch_size=2)])
        plan = parse_plan([nine, train, dict(train, steps=1), dict(nine, board_size=19)], {9, 19})
        self.assertEqual(plan.next_update(0).collects, ((StageKey(1, 1), Collect(9, 3)),))
        self.assertEqual(plan.next_update(1).collects, ())
        self.assertEqual(plan.next_update(1).key, StageKey(1, 2, 2))
        self.assertEqual(plan.next_update(2).key, StageKey(1, 3, 1))
        for cycle in (1, 2, 10**10):
            update = plan.next_update(3 * cycle)
            self.assertEqual(update.collects, (
                (StageKey(cycle, 4), Collect(19, 3)), (StageKey(cycle + 1, 1), Collect(9, 3))
            ))
            self.assertEqual(update.key, StageKey(cycle + 1, 2, 1))
            self.assertIsInstance(update.train, Train)
        with self.assertRaises(ValueError):
            plan.next_update(-1)

    def test_fixed_plan_identity_and_mode_boundaries(self):
        raw = Path("xiaqi/configs/plan_demo.toml").read_text(encoding="utf-8").encode()
        cfg = parse_config(raw, "id")
        self.assertEqual(cfg.identity, parse_config(raw.replace(b"steps = 2", b"steps = 7", 1), "id").identity)
        for a, b in [(b"min_games = 3", b"min_games = 4"), (b"steps = 2", b"steps = 1"),
                     (b"games_per_task = 2", b"games_per_task = 4"), (b"unroll = 0", b"unroll = 1")]:
            self.assertNotEqual(cfg.identity, parse_config(raw.replace(a, b), "id").identity)
        self.assertEqual(Limits.resolve(cfg, "collect", None, None, None).board_size, 9)
        for mode, size in (("train", 9), ("mixed", 19), ("collect", 13)):
            with self.assertRaises(ValueError):
                Limits.resolve(cfg, mode, None, None, None, size)

    def test_reject_missing_unknown_or_unbounded_cycle(self):
        raw = Path("xiaqi/configs/plan_demo.toml").read_text(encoding="utf-8").encode()
        for bad in (raw.split(b"[[plan]]")[0], raw.split(b'[[plan]]\nkind = "train"')[0],
                    raw.replace(b"min_games = 3", b"min_games = true"),
                    raw.replace(b"board_size = 19", b"board_size = []", 1),
                    raw.replace(b"board_size = 19", b"bad_key = 19", 1),
                    raw.replace(b'kind = "train"', b'kind = "train"\nextra = 0'),
                    raw.replace(b"board_size = 19, batch_size", b"board_size = 13, batch_size"),
                    raw.replace(b"games_per_task", b"games_per_round"),
                    raw.replace(b"steps = 2", b"steps = 0"),
                    raw.replace(b"[run]", b'[run]\nresign_policy = "auto_v1"').replace(
                        b"fast_budget = 2", b"fast_budget = 2\nresign_turns = 1")):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                parse_config(bad, "id")
