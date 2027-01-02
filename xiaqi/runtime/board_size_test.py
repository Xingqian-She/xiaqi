"""单尺寸实验端到端验收。每次 CLI 调用都重开引擎和 PostgreSQL。"""

import asyncio
import math
import os
from pathlib import Path
from unittest.mock import patch

from ..database.fixtures import TWO_PASSES
from ..database.store import open_database
from ..engine.replay import replay
from ..evaluate import evaluate
from ..experiment.files import locked_experiment
from ..match import match
from ..plan import StageKey
from ..test_support import ExperimentCase
from ..viewer.archive import Archive


class BoardSizeTest(ExperimentCase):
    def size_config(self, n):
        source = Path("xiaqi/configs/small.toml").read_text()
        self.assertIn("board_size = 9", source)
        path = self.runs / f"small-{n}.toml"
        path.write_text(source.replace("board_size = 9", f"board_size = {n}"))
        return str(path)

    def test_each_size_collects_trains_resumes_and_plays_with_updated_weights(self):
        for n in (9, 11, 13, 15, 17, 19):
            with self.subTest(n=n):
                self.check_experiment(n)

    def check_experiment(self, n):
        name = f"board-{n}"
        self.root = self.runs / name
        args = ("--mode", "mixed", "--steps", "1", "--show-games", "1")
        versions = []
        saved = None
        for step in (1, 2, 3):
            if saved is None:
                self.run_cli("new", name, "--config", self.size_config(n), *args)
            else:
                self.run_cli("resume", name, *args)
            records = self.last_run()
            start, = [r for r in records if r["kind"] in ("initial", "loaded")]
            if saved is None:
                versions.append(start["model_version"])
            else:
                self.assertEqual(start["snapshot_id"], saved.snapshot_id)
            self.assertEqual((start["model_step"], start["model_version"]), (step - 1, versions[-1]))
            sends = [r for r in records if r["kind"] == "send"]
            self.assertEqual([r["batches"][0]["board_size"] for r in sends if r["command"] == "train"], [n])
            requests = [r for r in sends if r["command"] == "selfplay"]
            rounds = [r for r in records if r["kind"] == "collection"]
            commits = [r for r in records if r["kind"] == "committed"]
            if step == 2:
                # 只补完首轮的第二步，采棋和提交都不能重做。
                self.assertEqual(requests + rounds + commits, [])
                self.assertEqual([r["game_ids"] for r in sends if r["command"] == "add_games"], [[2, 1]])
            else:
                request, = requests
                report, = rounds
                self.assertEqual((request["board_size"], request["games"]), (n, 2))
                self.assertEqual((report["committed"], len(commits)), (2, 2))
                for item in [report, *commits]:
                    self.assertEqual((item["board_size"], item["model_step"], item["model_version"]),
                                     (n, step - 1, versions[-1]))
            saved = self.snapshot
            metric, = [r for r in records if r.get("event") == "train_metrics"]
            self.assertEqual((saved.model_step, saved.plan_steps), (step, step))
            self.assertEqual((metric["model_step"], metric["model_version"]), (step, saved.model_version))
            self.assertNotIn(saved.model_version, versions)
            versions.append(saved.model_version)
            self.assertTrue(math.isfinite(metric["total_loss"]))
            self.assertGreater(metric["gradient_norm"], 0)
            self.assertEqual(metric["heads"]["value"]["by_depth"][0]["count"], 4)

        self.run_cli("doctor", name, "--verify")
        with locked_experiment(name, runs=self.runs) as exp, open_database(exp) as store:
            for step in (0, 2):
                turn = store.find_round(versions[step], StageKey(1 + step // 2, 1))
                self.assertIsNotNone(turn)
                self.assertEqual((turn.step, turn.target, turn.missing), (step, 2, []))
            rows = [row for page in store.pages(2) for row in page]
        self.assertEqual([r["model_step"] for r in rows], [2, 2, 0, 0])
        frames = replay(rows)
        for row, game in zip(rows, frames, strict=True):
            self.assertEqual((row["board_size"], row["max_moves"]), (n, 6))
            self.assertEqual((game["game_id"], game["board_size"]), (row["game_id"], n))
            self.assertTrue(all(len(b) == n*n for b in game["boards"]))
            self.assertTrue(all(0 <= m["id"] <= n*n for m in game["moves"]))
        archive = Archive(self.root)
        self.assertEqual([r["model_version"] for r in archive.rounds()], [versions[2], versions[0]])
        for item in archive.rounds():
            entry, = item["games"]
            shown = archive.game(item["round_id"], entry["game_id"])
            game = next(g for g in frames if g["game_id"] == entry["game_id"])
            self.assertEqual((shown["board_size"], shown["boards"]), (n, game["boards"]))
            self.assertEqual([t["action"]["vertex"] for t in shown["turns"]], [m["vertex"] for m in game["moves"]])

    def test_match_requires_same_size_for_both_experiments_and_opening(self):
        for name, n in (("a9", 9), ("a13", 13), ("b13", 13), ("g9", 9), ("g13", 13)):
            self.run_cli("new", name, "--config", self.size_config(n), "--init-only")
        for n in (9, 13):
            with locked_experiment(f"g{n}", runs=self.runs) as exp, open_database(exp) as store:
                stop = n*n
                store.append_game(dict(TWO_PASSES, board_size=n, max_moves=6, move_count=3, black_result=1,
                                       record_text=f"{stop-1}\n{stop}\n{stop}"))
        with patch.dict(os.environ, XIAQI_RUNS_DIR=str(self.runs)):
            for names in (("a9", "b13", "g13"), ("a13", "a9", "g13"), ("a13", "b13", "g9")):
                with self.subTest(names=names), self.assertRaisesRegex(ValueError, "board_size"):
                    asyncio.run(match(*names, pairs=1, plies=1, budget=2))
            paired = asyncio.run(match("a13", "b13", "g13", pairs=1, plies=1, budget=2))
            self.assertEqual([g["left_black"] for g in paired["games"]], [True, False])
            for game in paired["games"]:
                self.assertEqual((game["board_size"], game["moves"][0]), (13, 168))
            # 仅做胜负预测时按完整棋谱的实际尺寸复盘，不把动作当成 9 路开局。
            self.assertEqual(asyncio.run(evaluate("a9", "g13", games=1))["roots"], 3)
