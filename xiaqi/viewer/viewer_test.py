"""真实引擎、复盘子进程、实验及只读 HTTP 边界。"""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.engine.protocol_test import settings
from ..engine_client import open_engine
from ..run_test import ExperimentCase
from .archive import Archive, display_count, replay, RoundSnapshot
from .server import create_app


class ReviewTest(unittest.TestCase):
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

    def test_sample_count_and_no_writer_lock_on_empty_page(self):
        self.assertEqual(display_count(None,160), 8)
        self.assertEqual(display_count(None,2), 1)
        self.assertEqual(display_count(None,1), 0)
        for bad in [True, -1, 2, 3]:
            with self.assertRaises(ValueError):
                display_count(bad,2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with TestClient(create_app(root)) as web:
                self.assertEqual(web.get("/api/rounds").json()["rounds"], [])
                self.assertEqual(web.get("/api/resignation").json(), [])
                self.assertEqual(web.get("/events.jsonl").status_code,404)
            self.assertFalse(list(root.iterdir()))

    def test_seeded_sampling_is_observational_and_counts_all_games(self):
        async def collect(review, resign=False):
            cfg = settings()
            cfg["selfplay"].update(root_noise_fraction=.25, resign_enabled=resign,
                                   resign_threshold=1., resign_turns=1, resign_disable_probability=0.)
            events = []
            with tempfile.TemporaryDirectory() as folder:
                async with open_engine(Path(folder),cfg,lambda *args: None) as engine:
                    if review:
                        for ids in ([0,0], [3], [-1], [True], [0,1,2]):
                            reply = await engine.request("selfplay", games=3, review_games=ids)
                            self.assertEqual(reply["error"]["code"], "invalid_request")
                    reply = await engine.request("selfplay", games=3, on_event=events.append,
                                                 review_games=[2,0] if review else [], trial_resign=review)
                    self.assertTrue(reply["ok"], reply)
                    await engine.request("save_and_quit")
            return events, reply["result"]

        base, before = asyncio.run(collect(False))
        events, after = asyncio.run(collect(True))
        self.assertEqual([e["game"] for e in base], [e["game"] for e in events])
        self.assertEqual(before["forwards"],after["forwards"])
        self.assertTrue(all("review" not in e for e in base))
        self.assertEqual(after["resignation"]["natural"]["games"],3)
        self.assertEqual({e["local_game_id"] for e in events if "review" in e},{"g1","g3"})
        for event in events:
            if "review" not in event:
                continue
            turns = event["review"]["turns"]
            self.assertEqual(len(turns),event["game"]["move_count"])
            for turn in turns:
                a = turn["action"]
                self.assertAlmostEqual(a["p"],.75*a["p_model"]+.25*a["p_noise"])
                self.assertGreater(turn["time_ms"],0)
                self.assertEqual(turn["root"]["count"],4)
                self.assertGreaterEqual(a["count"],1)
                if a["terminal"]:
                    self.assertEqual(a["mean"],-a["v"])
        events, after = asyncio.run(collect(True,True))
        self.assertEqual(after["resignation"]["natural"]["games"],0)
        for event in events:
            if "review" in event:
                self.assertEqual(event["game"]["move_count"],0)
                self.assertEqual(len(event["review"]["turns"]),1)
                self.assertIsNone(event["review"]["turns"][0]["action"])


class ReviewIntegrationTest(ExperimentCase):
    def test_retention_restart_summary_redaction_and_tail(self):
        output = self.run_cli("new","go","--config","xiaqi/configs/small.toml","--mode","collect",
                              "--games","13","--show-games","1")
        self.assertIn("跳过展示",output)
        archive = Archive(self.root)
        rounds = archive.rounds()
        self.assertEqual([r["round"] for r in rounds],[6,5,4,3,2])
        self.assertEqual(len(list(archive.folder.glob("*.json"))),6)
        self.assertFalse((self.root/"tensorboard").exists())
        self.assertEqual(len(archive.summaries()),7)
        self.assertEqual(archive.summaries()[0]["resignation"]["natural"]["games"],1)
        for path in (self.root/"events.jsonl",archive.history):
            self.assertNotIn('"p_logit"',path.read_text())
        self.assertTrue(all("review" not in event for event in self.last_run()))
        self.assertTrue(all(len(r["games"]) == 1 for r in rounds))
        first = rounds[0]
        picked = first["games"][0]["game_id"]
        url = f'/api/rounds/{first["round_id"]}/games/{picked}'
        for _ in range(2):
            with TestClient(create_app(self.root)) as web:
                self.assertIn("逐手搜索",web.get("/").text)
                self.assertEqual(web.get("/api/rounds").json()["rounds"],rounds)
                self.assertEqual(len(web.get("/api/resignation").json()),7)
                self.assertEqual(web.get(f'/api/rounds/{first["run_id"]}-1/games/1').status_code,404)
                game = web.get(url).json()
                self.assertEqual(len(game["turns"]),game["move_count"])
                for turn in game["turns"]:
                    root = turn["root"]
                    self.assertIn("score_center", root)
                    self.assertGreaterEqual(root["model_score_stdev"], 0)
                    for row in (root, turn["action"]):
                        self.assertLessEqual(abs(row["mean"]), 1)
                        self.assertLessEqual(abs(row["utility"] - row["mean"]), .200001)
                        self.assertGreaterEqual(row["score_stdev"], 0)
                        self.assertIn("score_mean", row)
                self.assertEqual(len(game["boards"]),game["move_count"]+1)
                self.assertTrue(all(t["action"]["p_noise"] is None for t in game["turns"]))
        with patch("xiaqi.viewer.archive.replay", side_effect=ValueError("bad snapshot")):
            with self.assertRaises(ValueError):
                archive.publish(RoundSnapshot(dict(first,round_id="f"*32+"-1"),[({},{"index":0})],[0]))
        self.assertEqual(archive.rounds(),rounds)
        self.run_cli("resume","go","--mode","collect","--games","2","--show-games","0")
        self.assertEqual(archive.rounds(),rounds)

    def test_mixed_metrics_and_nonfatal_missing_replay_worker(self):
        self.env["XIAQI_REPLAY"] = str(self.runs/"missing")
        output = self.run_cli("new","go","--config","xiaqi/configs/small.toml","--mode","mixed","--steps","3")
        self.assertIn("复盘发布失败",output)
        self.assertEqual(Archive(self.root).rounds(),[])
        self.assertEqual(self.snapshot.model_step, 3)
        self.run_cli("resume","go","--mode","train","--steps","1")
        events = EventAccumulator(str(self.root/"tensorboard")).Reload()
        self.assertEqual([x.step for x in events.Scalars("loss/total")],[1,2,3,4])
        for head in ("policy","value","score_pdf","score_cdf","score_mean","score_stdev"):
            for level in ("d00_ROOT","d01","d02"):
                self.assertEqual([x.step for x in events.Scalars(f"labels/{head}/{level}")],[1,2,3,4])
        total = events.Scalars("loss/total")[-1].value
        parts = sum(events.Scalars(k)[-1].value for k in events.Tags()["scalars"]
                    if k.startswith("contribution/") and events.Scalars(k)[-1].step == 4)
        self.assertAlmostEqual(total,parts,places=5)
