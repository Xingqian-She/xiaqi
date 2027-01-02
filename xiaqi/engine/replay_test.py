"""用真实的 C++ 复盘程序核对 Python 返回的逐手数据。"""

import unittest

from .replay import replay


class ReplayTest(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(replay([]), [])

    def test_same_line_on_all_board_sizes(self):
        # 同一行在 9 路停一手，在大盘下一颗黑子。单色空区全部计入黑方面积。
        cases = [
            (13, "ABCDEFGHJKLMN", "D7", 162),
            (9, "ABCDEFGHJ", "pass", -7),
            (17, "ABCDEFGHJKLMNOPQR", "O5", 282),
            (11, "ABCDEFGHJKL", "E8", 114),
            (19, "ABCDEFGHJKLMNOPQRST", "F5", 354),
            (15, "ABCDEFGHJKLMNOP", "G6", 218),
        ]
        games = [dict(game_id=i, model_step=0, board_size=n, komi=7, ko_rule="positional", max_moves=1,
                      move_count=1, record_text="81 81:3 0:1", end_reason="move_limit",
                      black_result=1 if margin > 0 else -1)
                 for i, (n, _, _, margin) in enumerate(cases, 1)]
        for row, expected, game in zip(games, cases, replay(games), strict=True):
            n, columns, vertex, margin = expected
            with self.subTest(n=n):
                self.assertEqual(game["game_id"], row["game_id"])
                self.assertEqual(game["board_size"], n)
                self.assertEqual(game["columns"], columns)
                empty = "." * (n * n)
                self.assertEqual(game["boards"], [empty, empty if n == 9 else empty[:81] + "B" + empty[82:]])
                self.assertEqual(game["players"], ["B", "W"])
                self.assertEqual(game["moves"], [dict(id=81, vertex=vertex, total=4, selected=3)])
                self.assertEqual(game["end_reason"], "move_limit")
                self.assertEqual(game["black_result"], row["black_result"])
                self.assertEqual(game["black_margin"], margin)

    def test_tengen_is_the_middle_intersection(self):
        centers = {9: "E5", 11: "F6", 13: "G7", 15: "H8", 17: "J9", 19: "K10"}
        rows = [dict(game_id=n, model_step=0, board_size=n, komi=7, ko_rule="positional", max_moves=1,
                     move_count=1, record_text=str(n * n // 2), end_reason="move_limit", black_result=1)
                for n in centers]
        for (n, vertex), game in zip(centers.items(), replay(rows), strict=True):
            with self.subTest(n=n):
                self.assertEqual(game["board_size"], n)
                self.assertEqual(game["moves"][0]["vertex"], vertex)
                half = "." * (n * n // 2)
                self.assertEqual(game["boards"][1], half + "B" + half)

    def test_upper_right_captures_two_passes_and_resignations(self):
        for n, vertices in [
            (9, ["J8", "J9", "H9"]),
            (11, ["L10", "L11", "K11"]),
            (13, ["N12", "N13", "M13"]),
            (15, ["P14", "P15", "O15"]),
            (17, ["R16", "R17", "Q17"]),
            (19, ["T18", "T19", "S19"]),
        ]:
            with self.subTest(n=n):
                stop = n * n
                corner = stop - 1
                actions = [corner - n, corner, corner - 1, stop, stop]
                row = dict(game_id=1, model_step=0, board_size=n, komi=7, ko_rule="positional", max_moves=6,
                           move_count=5, record_text="\n".join(map(str, actions)),
                           end_reason="two_passes", black_result=1)
                resign = dict(row, game_id=2, record_text="", move_count=0, black_result=-1, end_reason="resignation")
                game, empty = replay([row, resign])
                cells = ["."] * stop
                boards = ["".join(cells)]
                for point, color in zip(actions[:3], "BWB", strict=True):
                    cells[point] = color
                    if point == corner - 1:
                        cells[corner] = "."
                    boards.append("".join(cells))
                self.assertEqual(game["boards"], boards + [boards[-1]] * 2)
                self.assertEqual(game["players"], list("BWBWBW"))
                self.assertEqual([m["vertex"] for m in game["moves"]], vertices + ["pass", "pass"])
                self.assertEqual(game["end_reason"], "two_passes")
                self.assertEqual(game["black_margin"], stop - 7)
                self.assertEqual(empty["boards"], [boards[0]])
                self.assertEqual(empty["players"], ["B"])
                self.assertEqual(empty["moves"], [])
                self.assertEqual(empty["black_result"], -1)
                self.assertEqual(empty["end_reason"], "resignation")
                self.assertIsNone(empty["black_margin"])

    def test_one_invalid_row_fails_the_batch_with_field_or_line(self):
        row = dict(game_id=1, model_step=0, board_size=19, komi=7, ko_rule="positional", max_moves=163,
                   move_count=2, record_text="361\n361", end_reason="two_passes", black_result=-1)
        for field in ("board_size", "max_moves"):
            with self.subTest(field=field):
                missing = dict(row)
                del missing[field]
                with self.assertRaisesRegex(ValueError, field):
                    replay([row, missing])
                with self.assertRaisesRegex(ValueError, field):
                    replay([row, dict(row, **{field: None})])
        for n in (7, 10, 12, 14, 16, 18, 21):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "board_size"):
                replay([row, dict(row, board_size=n)])
        for invalid in ("361\n362", "361\n361 362:1", "361\n361 361:1 361:2"):
            with self.assertRaisesRegex(ValueError, "record_text line 2"):
                replay([row, dict(row, record_text=invalid)])
        with self.assertRaisesRegex(ValueError, "record_text line 1"):
            replay([row, dict(row, board_size=13)])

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
