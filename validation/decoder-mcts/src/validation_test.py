"""独立 CPU 小模型验收。临时运行目录与正式输入、原训练库没有交集。"""

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .compare import Diff, compare, verified
from .files import HERE, ROOT, Probe, digest, lines, read, save
from .freeze import configure, freeze, inventory, select_batches
from .metrics import action_change, prediction_metrics, score, value_change
from .run_suite import allocate, run
from .schedule import schedule


class Arithmetic(unittest.TestCase):
    def test_inventory_checks_events_not_recovery_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights").mkdir()
            save(root / "checkpoints-latest.json", dict(model_step=804))
            events = []
            for step in (500, 600, 800):
                name = f"weights/step-{step:06}.pt"
                (root / name).touch()
                events.append(
                    dict(
                        kind="archive",
                        model_step=step,
                        model_version=str(step),
                        path=name,
                        snapshot_id=str(step),
                        weights_only=True,
                        experiment_id="fixture",
                    )
                )
            base = dict(identity=dict(experiment_id="fixture"), interval=100)
            log = root / "events.jsonl"
            save(log, "".join(json.dumps(e) + "\n" for e in events))
            available, info = inventory(root, base)
            self.assertEqual(sorted(available), [500, 600, 800])
            self.assertEqual(info["missing"][-1], 700)
            with log.open("a") as f:
                print(json.dumps(dict(events[-1], model_version="other")), file=f)
            with self.assertRaisesRegex(ValueError, "多版本"):
                inventory(root, base)

    def test_hand_count(self):
        games = [
            dict(opening=i, color=c, black_result=b, black_margin=3.0 * b, actions=[1, 2], end_reason="move_limit")
            for i, pair in enumerate(((1, -1), (1, 1), (0, 1)))
            for c, b in zip((1, -1), pair)
        ]
        got = score(games, 3)
        self.assertEqual((got["w"], got["d"], got["l"]), (3, 1, 2))
        self.assertEqual(got["rate"], 3.5 / 6)
        self.assertEqual(got["pairs"], [1, 0.5, 0.25])
        inverse = score([dict(g, color=-g["color"]) for g in games], 3)
        self.assertEqual(inverse["rate"] + got["rate"], 1.0)
        self.assertEqual(inverse["margin"], -got["margin"])
        for broken in (games[:-1], games + [games[0]], games[:-1] + [games[0]]):
            with self.assertRaises(ValueError):
                score(broken, 3)
        self.assertIsNone(score(games[:2], 1)["ci95"])

    def test_labels_and_error(self):
        # 非法点共一半，合法点 0 与 pass 的比例 1:3。全动作 CE 保留非法质量。
        logits = [math.log(0.125)] + [math.log(0.5 / 80)] * 80 + [math.log(0.375)]
        row = dict(
            z=-1,
            legal=[0, 81],
            action=0,
            label=[[0, 150], [81, 450]],
            predictions=[dict(log_p=logits, v=0.5), dict(log_p=logits, v=-0.5)],
        )
        x, y = prediction_metrics(row)
        self.assertAlmostEqual(x["illegal_mass"], 0.5)
        self.assertAlmostEqual(x["label_tv"], 0)
        self.assertAlmostEqual(x["ce"], -0.25 * math.log(0.125) - 0.75 * math.log(0.375))
        self.assertEqual((x["choice"], x["brier"], y["brier"]), (81, 0.5625, 0.0625))
        self.assertTrue(y["corrected_sign"])
        self.assertTrue(value_change(0.4, 0.6, -1)["amplified_value"])
        self.assertFalse(value_change(0.3, 0.6, 0)["amplified_value"])
        same = dict(
            root_choice=0,
            action=0,
            legal=[0, 81],
            prior=[0.6, 0.4],
            search=dict(budget=10, visits=[[0, 9], [81, 1]]),
        )
        delta = action_change(same, {0: -1, 81: 1})
        self.assertTrue(delta["amplified_choice"])
        self.assertFalse(delta["harmed"])
        self.assertTrue(action_change(dict(same, action=81), {0: -1, 81: 1})["improved"])
        self.assertTrue(action_change(dict(same, action=81), {0: 1, 81: -1})["harmed"])
        diff = Diff()
        diff.visit(0.1, 0.1000001)
        self.assertFalse(diff.first)
        diff.visit([1, 2, 0.1], [2, 1, 0.1003])
        self.assertEqual(diff.counts, {"numeric": 1, "exact": 2})

    def test_plan(self):
        points = [0, 500, 1000, 1500, 1900, 2000]
        s = dict(T=2000, P=1900, milestones=points, effective={"slow": 600}, pairs=100, extension_pairs=24)
        tasks = schedule(s, "full")
        self.assertEqual(sum(2 * m["pairs"] for m in tasks), 2176)
        self.assertEqual(len({(str(m["left"]), str(m["right"])) for m in tasks}), len(tasks))
        self.assertEqual(len(schedule(dict(s, T=0, P=None, milestones=[0]), "default")), 1)
        self.assertEqual(len(schedule(dict(s, T=0, P=None, milestones=[0]), "full")), 19)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "result-11").mkdir()
            self.assertEqual(allocate(Path(d)).name, "result-12")

    def test_selection(self):
        s = dict(
            T=800,
            P=700,
            milestones=[600, 700, 800],
            archives={
                str(n): dict(model_version=str(n), game_id=w) for n, w in [(600, 100), (700, 200), (800, 300)]
            },
        )
        h = dict(
            round_id=5, model_step=600, model_version="600", first_id=101, last_id=150, slow=1, count=50, target=50
        )
        post = dict(h, round_id=7, model_step=804, model_version="new", first_id=301, last_id=350)
        self.assertEqual(select_batches(s, [h, post]), (600, [5], [7]))
        for bad in (
            dict(h, count=49),
            dict(h, first_id=100),
            dict(h, last_id=301),
            dict(h, model_version="other"),
            dict(h, slow=0),
        ):
            self.assertEqual(select_batches(s, [bad, dict(post, count=35)]), (None, [], []))


class Integration(unittest.TestCase):
    def test_freeze_play_resume_and_compare(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            d = Path(tmp)
            d.chmod(0o755)
            engine = HERE / "build/xiaqi/src/engine/xiaqi_engine"
            env = {**os.environ, "XIAQI_RUNS_DIR": tmp, "XIAQI_ENGINE": str(engine)}
            text = (ROOT / "xiaqi/configs/small.toml").read_text()
            text = text.replace("archive_interval_steps = 100", "archive_interval_steps = 1")
            text = text.replace(
                "fixed_budget = 4",
                'budget_mode = "mixed"\nfast_budget = 2\nslow_budget = 8\nslow_probability = 0.8',
            )
            (d / "tiny.toml").write_text(text)

            def cli(*args):
                r = subprocess.run(
                    [sys.executable, "-m", "xiaqi", *args],
                    env=env,
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

            cli("new", "tiny", "--config", str(d / "tiny.toml"), "--init-only")
            cli("resume", "tiny", "--mode", "mixed", "--steps", "4")
            src = d / "tiny"
            inputs = d / "inputs"
            original = {p: digest(p) for p in src.rglob("*") if p.is_file()}
            with (src / ".writer.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "占用"):
                    freeze("busy", root=src, parent=inputs, fixture=True)
            frozen = freeze("first", 2, root=src, parent=inputs, fixture=True)
            self.assertEqual(original, {p: digest(p) for p in src.rglob("*") if p.is_file()})
            info = read(frozen / "input.json")
            self.assertEqual((info["T"], info["P"], info["H"]), (2, 1, 0))
            self.assertTrue(info["post_batches"])
            self.assertEqual(info["rules"]["max_moves"], 6)
            self.assertEqual(info["opening_length"], 2)
            newest = freeze("latest", root=src, parent=inputs, fixture=True)
            fresh = read(newest / "input.json")
            self.assertEqual((fresh["T"], fresh["post_batches"], fresh["opening_source"]), (4, [], "generated"))
            cli("resume", "tiny", "--mode", "mixed", "--steps", "2")
            self.assertEqual(read(frozen / "input.json"), info)
            with self.assertRaises(ValueError):
                freeze("first", 2, root=src, parent=inputs, fixture=True)
            with self.assertRaises(ValueError):
                freeze("missing", 3_000, root=src, parent=inputs, fixture=True)
            cfg = frozen / "config.toml"
            before = cfg.read_text()
            with Probe() as probe:
                cfg.write_text(before.replace("[run]", '[run]\nresign_policy = "auto_v1"'))
                with self.assertRaisesRegex(ValueError, "认输"):
                    configure(frozen, probe, True)
                cfg.write_text(before)
            args = argparse.Namespace(resume=None, input="first", suite="default", branches=True, batch=3)

            def execute():
                return run(args, parent=d, inputs=inputs, fixture=True)

            with patch("src.run_suite.branches", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    execute()
            failed = read(d / "result/manifest.json")
            self.assertEqual(failed["state"], "failed")
            self.assertEqual(len(failed["done"]), 2)
            args.resume = "result"
            first = execute()
            self.assertEqual(failed["done"]["main.1.0"], read(first / "manifest.json")["done"]["main.1.0"])
            with self.assertRaises(ValueError):
                execute()
            args.resume = None
            original_digest = digest(first / "manifest.json")
            second = execute()
            self.assertEqual(second.name, "result-2")
            self.assertEqual(digest(first / "manifest.json"), original_digest)
            self.assertIn("精确字段差异 0 项", (second / "comparison.md").read_text())
            self.assertIn("浮点超差 0 项", compare(first, second))
            manifest, summary = verified(second)
            self.assertIn("old/T", summary["diagnostics"])
            self.assertTrue(summary["branches"])
            self.assertTrue(summary["exact"])
            self.assertIn("1", summary["leaves"])
            self.assertIn("post/5", summary["diagnostics"])
            for row in lines(first / "diagnostics.jsonl"):
                if row["kind"] == "match":
                    self.assertEqual(row["ply"], 5)
                    self.assertEqual(len(row["predictions"]), 6)
                    self.assertEqual(row["metrics"][0]["tv"], 0)
                    self.assertEqual(
                        row["metrics"][1]["brier"], ((row["predictions"][1]["v"] - row["z"]) / 2) ** 2
                    )
            moves = second / "moves.jsonl"
            records = list(lines(moves))
            with moves.open("w") as f:
                for r in reversed(records):
                    print(json.dumps(r), file=f)
            manifest["files"][moves.name] = digest(moves)
            save(second / "manifest.json", manifest)
            self.assertIn("精确字段差异 0 项", compare(first, second))
            bad = next(r for r in records if "search" in r)
            bad["search"]["visits"][0][1] += 1
            moves.write_text("".join(json.dumps(r) + "\n" for r in records))
            with self.assertRaisesRegex(ValueError, "摘要"):
                verified(second)
            manifest["files"][moves.name] = digest(moves)
            save(second / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, f"{bad['game']}/{bad['ply']}"):
                verified(second)
            args.suite = "full"
            args.branches = False
            expanded = execute()
            expanded_m, expanded_s = verified(expanded)
            self.assertEqual(len(expanded_s["matches"]), 27)
            self.assertEqual(len(expanded_s["curves"]), 27)
            self.assertIn("仅比较", compare(first, expanded))
            args.input = "latest"
            args.suite = "default"
            no_future = execute()
            _, no_future_summary = verified(no_future)
            self.assertNotIn("post/0", no_future_summary["diagnostics"])
            self.assertIn("match/0", no_future_summary["diagnostics"])
            args.input = "first"
            (frozen / "2.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "摘要"):
                execute()
