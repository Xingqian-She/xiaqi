"""通过真实 CPU 引擎核对按请求选池、联合训练指标和原子提交。"""

import tempfile
import unittest
from pathlib import Path

from xiaqi.engine_client import open_engine, result
from .protocol_test import game, settings


def joint_settings() -> dict:
    """默认采棋用 9 路，三个池各自保留 8 个起点，默认策略门槛为 600。"""
    cfg = settings()
    cfg["selfplay"].update(budget_mode="mixed", fast_budget=100, slow_budget=600)
    pool = cfg.pop("pool")
    cfg["pools"] = [dict(pool, board_size=n) for n in (9, 19, 13)]
    return cfg


def games() -> list[dict]:
    """返回可全抽的两个池。两盘双停各有两个起点，四盘一手后认输各有一个。"""
    rows = [dict(game(i), board_size=13, record_text="169 169:600\n169 169:600") for i in (1, 2)]
    rows.extend(dict(game(i), board_size=19, move_count=1, black_result=1, end_reason="resignation",
                     record_text="0 0:300" if i <= 4 else "1 1:100") for i in range(3, 7))
    return rows


THIRTEEN = dict(board_size=13, batch_size=4, mini_batch_size=2)
NINETEEN = dict(board_size=19, batch_size=4, mini_batch_size=1, min_policy_visits=300)


class JointTrainTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    async def test_joint_counts_order_inheritance_progress_and_next_request(self):
        events = []
        progress = dict(game_id=6, plan_steps=1)
        async with open_engine(self.root, joint_settings(), lambda *_: None) as engine:
            added = result(await engine.request("add_games", games=games()))
            self.assertEqual(added["accepted"], list(range(1, 7)))
            self.assertFalse(added["status"]["ready"])
            previous = result(await engine.request("status"))
            reply = result(await engine.request("train", steps=1, batches=[THIRTEEN, NINETEEN],
                                                progress=progress, on_event=events.append))
            self.assertEqual(reply, dict(completed_steps=1, model_step=1))
            self.assertEqual(len(events), 1)
            metric = events[0]
            self.assertEqual((metric["event"], metric["model_step"]), ("train_metrics", 1))
            self.assertNotEqual(metric["model_version"], previous["model_version"])
            self.assertEqual([b["board_size"] for b in metric["batches"]], [13, 19])
            self.assertEqual([b["min_policy_visits"] for b in metric["batches"]], [600, 300])
            self.assertEqual(sum(b["batch_size"] // b["mini_batch_size"] for b in metric["batches"]), 6)
            for head, local, depths in (("policy", [6, 2], [6, 2, 0]), ("value", [10, 8], [8, 8, 2])):
                full = metric["heads"][head]
                parts = [b["heads"][head]["full"] for b in metric["batches"]]
                self.assertEqual([p["count"] for p in parts], local)
                self.assertEqual([d["count"] for d in full["by_depth"]], depths)
                self.assertEqual(full["full"]["count"], sum(local))
                self.assertAlmostEqual(full["full"]["mean"], sum(p["mean"] * p["count"] for p in parts) / sum(local))
            saved = result(await engine.request("save"))
            self.assertEqual({k: saved[k] for k in progress}, progress)
            self.assertEqual(saved["model_version"], metric["model_version"])
            for invalid in (dict(progress, game_id=5), dict(progress, plan_steps=0), dict(progress, extra=0)):
                rejected = await engine.request("train", steps=1, batches=[THIRTEEN], progress=invalid)
                self.assertEqual(rejected["error"]["code"], "invalid_request")
            self.assertEqual(result(await engine.request("status"))["model_version"], metric["model_version"])

            # 先算较短的池。显式 0 只训练 ROOT，未指定的深度和门槛都恢复配置值。
            short = dict(board_size=19, batch_size=4, mini_batch_size=4, unroll=0)
            reply = result(await engine.request("train", steps=2, batches=[short, THIRTEEN], on_event=events.append))
            self.assertEqual(reply, dict(completed_steps=2, model_step=3))
            self.assertEqual([e["model_step"] for e in events], [1, 2, 3])
            for event in events[1:]:
                self.assertEqual([b["unroll"] for b in event["batches"]], [0, 2])
                entry = event["batches"][0]
                self.assertEqual(entry["min_policy_visits"], 600)
                self.assertEqual(len(entry["heads"]["value"]["by_depth"]), 1)
                self.assertEqual(entry["heads"]["policy"]["full"]["count"], 0)
                self.assertEqual([d["count"] for d in event["heads"]["value"]["by_depth"]], [8, 4, 2])
            single = dict(short, unroll=5)
            result(await engine.request("train", steps=1, batches=[single], on_event=events.append))
            self.assertEqual([d["count"] for d in events[-1]["heads"]["value"]["by_depth"]], [4, 4, 0, 0, 0, 0])
            self.assertEqual(events[-1]["heads"]["policy"]["full"]["count"], 0)
            self.assertEqual(result(await engine.request("train", steps=1))["completed_steps"], 0)
            state = result(await engine.request("status"))
            self.assertEqual((state["model_step"], state["board_size"], state["min_policy_visits"]), (4, 9, 600))
            saved = result(await engine.request("save_and_quit"))
            self.assertEqual({k: saved[k] for k in progress}, progress)

    async def test_pool_threshold_follows_its_own_budget_and_overrides_last_one_request(self):
        cfg = joint_settings()
        cfg["selfplay"]["by_size"] = {"19": {"slow_budget": 300}}
        cfg["training"]["min_policy_visits"] = 600  # 只校验默认 9 路。
        nineteen = dict(board_size=19, batch_size=4, mini_batch_size=2)
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            result(await engine.request("add_games", games=games()))
            for batches, thresholds, policy, value in [
                ([THIRTEEN, nineteen], [600, 300], [6, 2], [10, 8]),
                ([THIRTEEN, dict(nineteen, min_policy_visits=301)], [600, 301], [6, 0], [10, 8]),
                ([nineteen, THIRTEEN], [300, 600], [2, 6], [8, 10]),
            ]:
                events = []
                result(await engine.request("train", steps=1, batches=batches, on_event=events.append))
                parts = events[0]["batches"]
                self.assertEqual([b["min_policy_visits"] for b in parts], thresholds)
                self.assertEqual([b["heads"]["policy"]["full"]["count"] for b in parts], policy)
                self.assertEqual([b["heads"]["value"]["full"]["count"] for b in parts], value)
            self.assertEqual(result(await engine.request("status"))["min_policy_visits"], 600)
            result(await engine.request("save_and_quit"))

    async def test_deficits_are_ordered_and_invalid_plans_fail_even_before_import(self):
        events = []
        async with open_engine(self.root, joint_settings(), lambda *_: None) as engine:
            start = result(await engine.request("status"))
            invalid = [[], {}, None, [THIRTEEN, THIRTEEN], [THIRTEEN, {}]]
            invalid.extend([dict(NINETEEN, board_size=n)] for n in (10, 11, True))
            for bad in invalid:
                reply = await engine.request("train", steps=1, batches=bad, on_event=events.append)
                self.assertEqual(reply["error"]["code"], "invalid_request")
            for overrides in (dict(batch_size=0), dict(batch_size=9), dict(mini_batch_size=0),
                              dict(mini_batch_size=3), dict(unroll=-1), dict(unroll=False),
                              dict(min_policy_visits=0), dict(min_policy_visits=1.2), dict(unrol=2)):
                reply = await engine.request("train", steps=1, batches=[THIRTEEN, dict(NINETEEN, **overrides)])
                self.assertEqual(reply["error"]["code"], "invalid_request", overrides)
            for args in (dict(steps=1, board_size=9), dict(steps=2, progress=dict(game_id=0, plan_steps=0)),
                         dict(steps=1, progress=dict(game_id=0, plan_steps=2)),
                         dict(steps=1, progress=dict(game_id=0, plan_steps=-1))):
                reply = await engine.request("train", batches=[THIRTEEN], **args)
                self.assertEqual(reply["error"]["code"], "invalid_request")
            batches = [dict(THIRTEEN, batch_size=2), dict(NINETEEN, batch_size=6)]
            empty = result(await engine.request("train", steps=1, batches=batches, on_event=events.append))
            self.assertEqual([d["board_size"] for d in empty["deficits"]], [13, 19])
            self.assertEqual(result(await engine.request("status")), start)
            result(await engine.request("add_games", games=games()[1:]))
            missing = result(await engine.request("train", steps=2, batches=batches, on_event=events.append))
            self.assertEqual(missing, dict(completed_steps=0, model_step=0, deficits=[
                dict(board_size=13, window_count=2, required_windows=4, missing_windows=2),
                dict(board_size=19, window_count=4, required_windows=6, missing_windows=2),
            ]))
            self.assertEqual(events, [])
            self.assertEqual(result(await engine.request("status"))["model_version"], start["model_version"])
            result(await engine.request("add_games", games=games()[:1]))
            ok = result(await engine.request("train", steps=1, batches=[THIRTEEN, NINETEEN]))
            self.assertEqual(ok["completed_steps"], 1)
            result(await engine.request("save_and_quit"))
