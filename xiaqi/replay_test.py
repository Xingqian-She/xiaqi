"""用真实的 C++ 复盘程序核对 Python 返回的逐手数据。"""

import unittest

from .replay import replay


class ReplayTest(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(replay([]), [])

    def test_replay_capture_pass_and_zero_move_resignation(self):
        row = dict(game_id=7, model_step=0, komi=7, max_moves=163, ko_rule="positional", board_size=9,
                   move_count=5, record_text="9\n0\n1 1:7 81:2\n81\n81", end_reason="two_passes", black_result=1)
        resign = dict(row, game_id=8, move_count=0, record_text="", end_reason="resignation", black_result=-1)
        game, empty = replay([row, resign])
        self.assertEqual(game["columns"],"ABCDEFGHJ")
        self.assertEqual(game["players"], list("BWBWBW"))
        self.assertEqual(game["boards"][2][0], "W")
        self.assertEqual(game["boards"][3][0], ".")
        self.assertEqual(game["boards"][3], game["boards"][5])
        self.assertEqual(game["moves"][2], {"id": 1, "vertex": "B1", "total": 9, "selected": 7})
        self.assertEqual(game["moves"][4]["vertex"], "pass")
        self.assertEqual(game["black_margin"], 74)
        self.assertEqual(empty["boards"], ["."*81])
        self.assertIsNone(empty["black_margin"])
        with self.assertRaises(ValueError):
            replay([dict(row, black_result=-1)])
