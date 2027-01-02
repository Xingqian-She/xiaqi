"""自动认输统计门槛、名单及已提交逻辑轮跨进程测试。"""

import math
import random
import unittest
from pathlib import Path

from .database.store import open_database
from .database.fixtures import TWO_PASSES
from .experiment.config import parse_config
from .experiment.files import locked_experiment
from .plan import StageKey
from .resignation import Decision, THRESHOLDS, check_trial_settings, decide, merge_trials, safe_error_rate
from .test_support import ExperimentCase


def report(active=None, *, wins=0, draws=0, future=5, n=100, games=160):
    def group(size):
        return dict(games=size, rows=[
            dict(threshold=t, wins=wins if size and i == 0 else 0, draws=draws if size and i == 0 else 0,
                 losses=n - wins - draws if size and i == 0 else 0, turn_sum=n * 10 if size and i == 0 else 0,
                 saved_moves=n * (1+future) if size and i == 0 else 0)
            for i, t in enumerate(THRESHOLDS)
        ])
    return dict(enabled=active is not None, threshold=active or -.95, turns=3,
                natural=group(games), exempt=group(games - games//5 if active else 0))


class ResignationTest(unittest.TestCase):
    def test_engine_threshold_order_and_inactive_size_must_match_calibration(self):
        settings = {"trial_thresholds": [-.9, -.95, -.98, -.99],
                    "by_size": {"9": {"resign_turns": 3}, "19": {"resign_turns": 3}}}
        check_trial_settings(settings)
        with self.assertRaisesRegex(ValueError, "档位"):
            check_trial_settings(dict(settings, trial_thresholds=[-.9, -.98, -.95, -.99]))
        settings["by_size"]["19"]["resign_turns"] = 2
        with self.assertRaisesRegex(ValueError, "19"):
            check_trial_settings(settings)

    def test_config_defaults_do_not_change_identity(self):
        base = Path("xiaqi/configs/first_train.toml").read_bytes()
        before = parse_config(base, "test")
        self.assertEqual(before.resign_policy, "fixed")
        updated = base.replace(b"7200", b"86400").replace(b"archive_interval_steps = 100",
                                                          b"archive_interval_steps = 0")
        cfg = parse_config(updated + b'\nresign_policy="auto_v1"', "test")
        self.assertEqual(cfg.identity, before.identity)
        for invalid in (b'resign_policy="auto"', b'resign_polcy="auto_v1"'):
            with self.assertRaises(ValueError):
                parse_config(base + b"\n" + invalid, "test")

    def test_exact_limits_vs_integer_tail(self):
        for n in (0, 1, 216, 217, 550, 1024, 2560):
            for e in range(min(50, n + 1)):
                numerator = sum(math.comb(n, k) * 49 ** (n-k) for k in range(e + 1))
                self.assertEqual(safe_error_rate(e, n), numerator * 80 <= 50 ** n, (e,n))

    def test_evidence_gain_hysteresis_and_reenable(self):
        def choose(reports):
            return decide(reports, 160, random.Random(42))
        self.assertIsNone(choose([]).threshold)
        self.assertIsNone(choose([report()] * 4).threshold)
        self.assertIsNone(choose([report(n=43)] * 5).threshold)
        self.assertIsNone(choose([report(future=4)] * 16).threshold)
        enabled = choose([report()] * 5)
        self.assertEqual(enabled.threshold, -.9)
        self.assertEqual(len(set(enabled.allowed)), 32)
        self.assertFalse(choose([report(-.9, draws=4)] * 16).allowed)
        self.assertEqual(choose([report()] * 17 + [report(wins=60)]).threshold, -.9)

        # 自然完局在启用后有选择偏差。即使自然组完美，豁免组有过量误判仍须收紧。
        bad = report(-.9)
        bad["exempt"] = report(-.9, wins=10)["exempt"]
        for group in (bad["natural"], bad["exempt"]):
            group["rows"][1].update(losses=80, turn_sum=900, saved_moves=480)
        self.assertEqual(choose([bad] * 4).threshold, -.95)
        bad["exempt"]["rows"][1]["saved_moves"] = 400
        self.assertIsNone(choose([bad] * 4).threshold)
        safe = report(-.95, future=8)
        self.assertEqual(choose([safe] * 4).threshold, None)
        self.assertEqual(choose([safe] * 5).threshold, -.9)
        self.assertEqual(choose([report()] * 17 + [bad]).threshold, -.9)

    def test_missing_maps_to_request_indices(self):
        d = Decision(-.99, [1, 5], [], 6)
        self.assertEqual(d.request([0, 2, 3, 5, 6], 10)["resign_allowed"], [3])
        with self.assertRaises(ValueError):
            d.request([1], 9)
        with self.assertRaises(ValueError):
            merge_trials(report(-.9), report(-.95))

    def test_auto_errors_include_draws_even_if_no_triggering_player_wins(self):
        decision = decide([report(draws=2)] * 5, 160, random.Random(42))
        self.assertEqual(decision.candidates[0]["hits"], 500)
        self.assertEqual(decision.candidates[0]["errors"], 10)
        self.assertIsNone(decision.threshold)


class RoundTest(ExperimentCase):
    def test_partial_allowlist_survives_reopen_and_missing_report_is_excluded(self):
        source = Path("xiaqi/configs/small.toml").read_text()
        path = self.runs / "auto.toml"
        source = source.replace("games_per_task = 2", "games_per_task = 160").replace(
            "[pool]", "[[pools]]\nboard_size = 9"
        )
        path.write_text(source + '\nresign_policy = "auto_v1"\n[[pools]]\nboard_size = 19\n'
                        'target_windows = 8\nmin_train_windows = 4\n')
        self.run_cli("new", "go", "--config", str(path), "--init-only")
        version = self.snapshot.model_version
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            # 独立的历史统计夹具。每个决定先登记，再记录一次按当轮核对的汇总。
            for _ in range(5):
                turn = store.new_round(version, 0, 160, [], 9)
                d = store.resignation(turn, auto=True)
                self.assertIsNone(d.threshold)
                serial = store.reserve(turn.id)
                games = [dict(TWO_PASSES, model_step=0, opening=i, round_id=turn.id, collection_id=serial)
                         for i in range(160)]
                for game in games:
                    store.append_game(game)
                store.record_trials(turn, d, report(), games)
            nineteen = store.new_round(version, 0, 160, [], 19)
            self.assertEqual(store.resignation(nineteen, auto=True).rounds, 0)
            turn = store.new_round(version, 0, 160, [], 9, StageKey(1, 1))
            d = store.resignation(turn, auto=True)
            self.assertEqual(d.threshold, -.9)
            serial = store.reserve(turn.id)
            for i in range(62):
                store.append_game(dict(TWO_PASSES, model_step=0, opening=i, round_id=turn.id, collection_id=serial))
            # 模拟提交过 62 盘后没有试算回执而退出。
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            resumed = store.find_round(version, StageKey(1, 1))
            self.assertEqual(len(resumed.missing), 98)
            self.assertEqual(d, store.resignation(resumed, auto=True))
            allowed = d.request(resumed.missing, 160)["resign_allowed"]
            self.assertEqual([i+62 for i in allowed], [i for i in d.allowed if i >= 62])
        output = self.run_cli("resume", "go", "--mode", "mixed", "--steps", "1")
        self.assertIn("已提交 98", output)
        self.assertEqual(self.snapshot.plan_steps, 1)
        with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
            other = store.new_round(version, 0, 160, [], 9)
            self.assertEqual(store.resignation(other, auto=True).rounds, 5)
