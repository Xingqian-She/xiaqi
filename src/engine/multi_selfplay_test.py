"""用真实棋谱和推理计数检查各尺寸的配置、预算与任务切换。"""

import asyncio
import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from xiaqi.engine_client import DEFAULT_ENGINE, open_engine, result
from xiaqi.replay import replay

from .protocol_test import settings


def two_sizes() -> dict:
    """返回独立的 9、19 路配置。公共预算混合，默认 9 路单独切回固定预算。"""
    cfg = settings()
    pool = cfg.pop("pool")
    cfg["pools"] = [dict(pool, board_size=n) for n in (19, 9)]
    cfg["selfplay"].update(
        max_moves=2, max_depth=1, budget_mode="mixed", fast_budget=2, slow_budget=8,
        slow_probability=1.0, segment_length=5, komi=7, encoder_batch_size=2, decoder_batch_size=2,
        by_size={
            "9": dict(budget_mode="fixed", slow_budget=6),
            "19": dict(segment_length=1, komi=6.5, root_noise_fraction=0.25,
                       encoder_batch_size=1, decoder_batch_size=1, encoder_cache_bytes=0, use_kv_cache=False),
        },
    )
    return cfg


class MultiSelfPlayTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    async def test_nonconstant_model_matches_full_prefix_with_eviction_and_slot_reuse(self):
        async def collect(cached, wait, *, encoder=True):
            cfg = settings()
            cfg["selfplay"].update(
                max_depth=0, parallel_games=3, segment_length=2, budget_mode="mixed",
                fast_budget=2, slow_budget=96, slow_probability=.5, root_noise_fraction=.8,
                root_noise_concentration=1., use_kv_cache=cached, encoder_batch_size=3,
                decoder_batch_size=2, encoder_batch_threshold=3, encoder_max_wait_rounds=wait,
                encoder_cache_bytes=2 * 82 * 32 * 4 * 3 if encoder else 0,
            )
            events = []
            async with open_engine(self.root, cfg, lambda *_: None) as engine:
                stats = result(await engine.request("selfplay", games=7, collection_id=1,
                                                     review_games=list(range(6)), on_event=events.append))
                result(await engine.request("save_and_quit"))
            if encoder:
                self.assertGreater(stats["encoder_cache"]["evictions"], 0)
            else:
                self.assertEqual(stats["encoder_cache"]["hits"], 0)
            self.assertGreater(len(stats["backup_depths"]) - 1, 2)
            self.assertEqual(sorted(e["opening_index"] for e in events), list(range(7)))
            events.sort(key=lambda e: e["opening_index"])
            rows = [dict(game_id=i+1, **e["game"]) for i, e in enumerate(events)]
            turns = [t for e in events if "review" in e for t in e["review"]["turns"]]
            self.assertEqual(len(turns), sum(r["move_count"] for r in rows[:6]))
            self.assertGreater(len({t["root"]["v"] for t in turns}), 1)
            scores = [(t["root"]["v"], t["root"]["mean"], t["action"]["p_logit"],
                       t["action"]["v"], t["action"]["mean"]) for t in turns]
            return rows, stats["root_backups"], scores

        # 同权重、同开局随机流，按开局序号对齐，允许物理分批和完局顺序改变。
        reference, backups, expected = await collect(False, 0)
        self.assertEqual(len(replay(reference)), 7)
        for wait, encoder in ((0, True), (8, True), (8, False)):
            rows, visits, actual = await collect(True, wait, encoder=encoder)
            self.assertEqual(rows, reference)
            self.assertEqual(visits, backups)
            for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
                for x, y in zip(a, b, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5, msg=f"wait={wait}, encoder={encoder}, turn={index}")

    async def test_opt_in_encoder_budget_precedes_games_and_uses_active_slots(self):
        cfg = two_sizes()
        row = 82 * 32 * 4
        cfg["selfplay"]["encoder_cache_bytes"] = 2 * row - 1
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            for side, games, capacity in ((9, 2, 0), (9, 1, 1), (19, 1, 0)):
                events = []
                data = result(await engine.request("selfplay", games=games, board_size=side,
                                                    report_cache=True, on_event=events.append))
                self.assertEqual([e["event"] for e in events], ["encoder_cache"] + ["game_finished"] * games)
                budget = events[0]["encoder_cache"]
                self.assertEqual(budget["row_bytes"], (side * side + 1) * 32 * 4)
                self.assertEqual((budget["slots"], budget["rows_per_slot"]), (games, capacity))
                for key, value in budget.items():
                    self.assertEqual(data["encoder_cache"][key], value)
                self.assertEqual(data["encoder_cache"]["peak_bytes"], row * capacity)
            bad = await engine.request("selfplay", games=1, report_cache=1)
            self.assertEqual(bad["error"]["code"], "invalid_request")
            result(await engine.request("save_and_quit"))

    async def test_cuda_cache_remeasures_after_release_and_can_run_without_a_row(self):
        # 只扩大预算数字，触发回收和极低余量路径，无需实际占满设备。
        cfg = two_sizes()
        cfg["engine"]["device"] = "cuda"
        cfg["selfplay"]["encoder_cache_bytes"] = 1 << 50
        cfg["selfplay"]["by_size"]["19"].update(encoder_cache_bytes=1 << 20, forward_reserve_bytes=1 << 50,
                                               use_kv_cache=True)
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            probe = result(await engine.request("search_probe", prefixes=[[]]))
            cache = probe["encoder_cache"]
            self.assertIn("before_release", cache)
            free = cache["after_release"]["free_bytes"]
            self.assertEqual(cache["limit_bytes"], max(0, free - (3 << 30)))
            events = []
            stats = result(await engine.request("selfplay", board_size=19, games=1, report_cache=True,
                                                on_event=events.append))
            self.assertEqual([e["event"] for e in events], ["encoder_cache", "game_finished"])
            self.assertIn("after_release", events[0]["encoder_cache"])
            self.assertEqual(events[0]["encoder_cache"]["limit_bytes"], 0)
            fixed = stats["encoder_cache"]["fixed"]
            self.assertEqual(fixed, events[0]["encoder_cache"]["fixed"])
            self.assertEqual((fixed["requested"], fixed["actual"]), ("branch_a", "full_prefix"))
            self.assertEqual(fixed["fallback_reason"], "insufficient_free_memory")
            self.assertGreater(fixed["required_bytes"], 0)
            self.assertEqual(stats["cache_bytes"], 0)
            self.assertEqual(stats["root_backups"], 2 * 8)
            self.assertEqual(stats["encoder_cache"]["peak_bytes"], 0)
            self.assertEqual(stats["encoder_cache"]["requests"], stats["forwards"]["encoder"]["samples"])
            result(await engine.request("save_and_quit"))

    def test_preflight_rejects_bad_inactive_overrides(self):
        cfg = two_sizes()
        common = cfg["selfplay"]
        common["temperature_end"] = 0.5
        for fields, reason in [
            ({"board_size": 19}, "board_size"), ({"by_size": {}}, "by_size"), ({"typo": 1}, "typo"),
            ({"segment_length": 0}, "segment_length"), ({"fixed_budget": True}, "fixed_budget"),
            ({"temperature": 0.3}, "temperature_end"), ({"slow_budget": 2}, "fast_budget"),
            ({"resign_turns": 0}, "resign_turns"), ({"parallel_games": 0}, "parallel_games"),
            ({"max_moves": -1}, "max_moves"), ({"encoder_cache_bytes": -1}, "encoder_cache_bytes"),
            ({"encoder_batch_size": 0}, "encoder_batch_size"), ({"decoder_batch_size": -1}, "decoder_batch_size"),
            ({"encoder_batch_threshold": 0}, "encoder_batch_threshold"),
            ({"encoder_max_wait_rounds": -1}, "encoder_max_wait_rounds"),
            ({"inference_batch_size": 2}, "inference_batch_size"),
            ([], "object"),
        ]:
            with self.subTest(fields=fields):
                common["by_size"] = {"19": fields}
                self.check_invalid(cfg, "19", reason)
        for invalid in ([], {"09": {}}, {"11": {}}, {"10": {}}):
            common["by_size"] = invalid
            self.check_invalid(cfg, "by_size")

    def test_latent_config_matches_templates_and_rejects_each_invalid_dimension(self):
        binary = os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE)
        for name in ("small", "plan_demo", "first_train"):
            cfg = tomllib.loads(Path(f"xiaqi/configs/{name}.toml").read_text(encoding="utf-8"))
            cfg.pop("run")
            cfg.pop("plan")
            reply = subprocess.run([binary, "--check", json.dumps(cfg)], check=True,
                                   capture_output=True, text=True, timeout=15)
            self.assertEqual(json.loads(reply.stdout)["model"], cfg["model"])
        self.assertEqual(cfg["model"], dict(width=512, heads=8, ffn_width=1408, representation_layers=12,
                                           dynamics_layers=6, prediction_layers=2, latent_tokens=4, value_hidden_dim=256,
                                           board_rope_base=24, depth_rope_base=14, layer_scale=.1))
        for field in ("representation_layers", "dynamics_layers", "prediction_layers", "latent_tokens",
                      "value_hidden_dim", "encoder_layers", "decoder_layers"):
            with self.subTest(field=field):
                cfg = settings()
                cfg["model"][field] = 0
                self.check_invalid(cfg, "model." + field)

    def check_invalid(self, config, *fragments):
        reply = subprocess.run([os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE), "--check", json.dumps(config)],
                               capture_output=True, text=True, timeout=15)
        self.assertNotEqual(reply.returncode, 0)
        for fragment in fragments:
            self.assertIn(fragment, reply.stderr)

    async def test_all_sizes_build_their_own_rules_and_inherit_common_fields(self):
        cfg = settings()
        pool = cfg.pop("pool")
        sizes = (9, 11, 13, 15, 17, 19)
        cfg["pools"] = [dict(pool, board_size=n) for n in sizes]
        common = cfg["selfplay"]
        del common["max_moves"]
        common.update(resign_enabled=True, resign_threshold=1.0, resign_turns=1, resign_disable_probability=0.0,
                      by_size={"9": {"komi": 0.5}, "15": {"max_moves": 10}})
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            for n in sizes:
                events = []
                result(await engine.request("selfplay", games=1, board_size=n, on_event=events.append))
                game = events[0]["game"]
                self.assertEqual((game["board_size"], game["komi"]), (n, 0.5 if n == 9 else 7))
                self.assertEqual(game["max_moves"], 10 if n == 15 else 2 * n * n + 1)
                self.assertEqual((game["end_reason"], game["move_count"]), ("resignation", 0))
            result(await engine.request("save_and_quit"))

    async def test_probe_selects_segments_batching_and_budget_without_changing_defaults(self):
        cfg = two_sizes()
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            before = result(await engine.request("status"))
            for select, n, budget in [({"board_size": 9}, 9, 4), ({"board_size": 19}, 19, 8), ({}, 9, 4)]:
                events = []
                report = result(await engine.request("search_probe", prefixes=[[], []],
                                                     on_event=events.append, **select))
                self.assertFalse(events)
                self.assertEqual((report["board_size"], report["root_backups"]), (n, 2 * budget))
                self.assertEqual(report["probe_backups"], [budget, budget])
                self.assertEqual(report["encoder_cache"]["fixed"]["actual"], "branch_a" if n == 9 else "full_prefix")
                forwards = report["forwards"]
                batching = report["batching"]
                self.assertEqual(batching["encoder_trigger"], 1 if n == 19 else 2)
                self.assertEqual(batching["triggers"]["initial"], 1)
                self.assertEqual(batching["pending"], 0)
                self.assertEqual(forwards["decoder_prefix"]["samples"] > 0, n == 9)
                self.assertEqual(report["encoder_cache"]["limit_bytes"] > 0, n == 9)
                if n == 19:
                    self.assertEqual(forwards["prepare"]["samples"], forwards["prepare"]["batches"])
                else:
                    self.assertEqual(forwards["prepare"]["batches"], 1)
            # 右上角 360 仅在 19 路合法。非法请求不能改变默认尺寸或占用正式开局编号。
            result(await engine.request("search_probe", prefixes=[[360]], board_size=19))
            for command, args in [("selfplay", dict(games=2, board_size=13)),
                                  ("search_probe", dict(prefixes=[[360]])),
                                  ("search_probe", dict(prefixes=[[]], board_size=13)),
                                  ("eval_move", dict(prefix=[], budget=2, board_size=19)),
                                  ("train", dict(steps=1, board_size=19))]:
                reply = await engine.request(command, **args)
                self.assertEqual(reply["error"]["code"], "invalid_request")
            self.assertEqual(result(await engine.request("status")), before)
            events = []
            result(await engine.request("selfplay", games=1, on_event=events.append))
            self.assertEqual(events[0]["local_game_id"], "g1")
            result(await engine.request("save_and_quit"))

    async def test_physical_batch_sizes_and_waits_account_for_every_encoded_row(self):
        cfg = settings()
        # 限深 1 时慢盘也可能只算一个叶，其余访问复用该叶，无法让另一盘排队八轮。
        cfg["selfplay"].update(max_moves=2, max_depth=0, budget_mode="mixed", fast_budget=1,
                               slow_budget=32, slow_probability=0.5, profile_search=True)
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            report = result(await engine.request("selfplay", games=4, collection_id=1))
            batches = report["batching"]
            self.assertEqual((batches["encoder_batch_size"], batches["decoder_batch_size"]), (32, 32))
            self.assertEqual((batches["encoder_trigger"], batches["encoder_max_wait_rounds"]), (4, 8))
            self.assertEqual(batches["pending"], 0)
            self.assertEqual(batches["triggers"]["initial"], 1)
            self.assertGreater(batches["triggers"]["max_wait"], 0)
            self.assertGreater(batches["triggers"]["no_ready"], 0)
            self.assertEqual(max(map(int, batches["wait_rounds"])), 8)
            self.assertGreater(batches["wait_ms"], 0)
            cache = report["encoder_cache"]
            samples = report["forwards"]["encoder"]["samples"]
            self.assertEqual(sum(batches["wait_rounds"].values()), samples)
            self.assertEqual(samples, cache["requests"] - cache["hits"])
            for forward in report["forwards"].values():
                sizes = forward["batch_sizes"]
                self.assertEqual(sum(sizes.values()), forward["batches"])
                self.assertEqual(sum(int(k) * v for k, v in sizes.items()), forward["samples"])
            result(await engine.request("save_and_quit"))

    async def test_interrupt_reports_actual_size_and_does_not_leak_request_options(self):
        cfg = two_sizes()
        cfg["selfplay"]["by_size"]["19"].update(resign_enabled=True, resign_threshold=1.0,
                                                 resign_disable_probability=0.0, resign_turns=1)
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            delivered = asyncio.Event()
            task = asyncio.create_task(engine.request("selfplay", board_size=19, games=1000, trial_resign=True,
                                                      resign_threshold=None, resign_allowed=[],
                                                      on_event=lambda _: delivered.set()))
            await asyncio.wait_for(delivered.wait(), 15)
            status = result(await engine.request("status"))
            self.assertEqual((status["task"], status["board_size"], status["min_policy_visits"]), ("selfplay", 9, 1))
            result(await engine.request("stop_task"))
            reply = await task
            self.assertEqual(reply["error"]["code"], "interrupted")
            partial = reply["result"]
            self.assertEqual((partial["board_size"], partial["slow_budget"]), (19, 8))
            self.assertFalse(partial["resignation"]["enabled"])
            for selection, size, moves in [({"board_size": 19}, 19, 0), ({}, 9, 2)]:
                events = []
                result(await engine.request("selfplay", games=1, on_event=events.append, **selection))
                game = events[0]["game"]
                self.assertEqual((game["board_size"], game["move_count"]), (size, moves))
                self.assertEqual(game["end_reason"] == "resignation", size == 19)
            result(await engine.request("save_and_quit"))

    async def test_collect_import_joint_update_and_reload(self):
        cfg = two_sizes()
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            initial = result(await engine.request("status"))
            games = []
            for selection, n in [({"board_size": 9}, 9), ({"board_size": 19}, 19), ({}, 9)]:
                events = []
                report = result(await engine.request("selfplay", games=2, review_games=[0],
                                                     on_event=events.append, **selection))
                self.assertEqual((report["board_size"], report["slow_budget"]), (n, 6 if n == 9 else 8))
                self.assertEqual((report["model_step"], report["model_version"]), (0, initial["model_version"]))
                self.assertEqual(report["completed_games"], 2)
                self.assertEqual(len(events), 2)
                for event in events:
                    game = event["game"]
                    self.assertEqual(event["model_version"], initial["model_version"])
                    self.assertEqual((game["board_size"], game["komi"]), (n, 7 if n == 9 else 6.5))
                    self.assertEqual((game["max_moves"], game["move_count"]), (2, 2))
                    self.assertEqual(event["slow_moves"], 0 if n == 9 else 2)
                    if len(games) < 4:
                        games.append(dict(game, game_id=1 + len(games)))
                turns = next(e["review"]["turns"] for e in events if "review" in e)
                for turn in turns:
                    self.assertEqual(turn["root"]["count"], 4 if n == 9 else 8)
                    self.assertEqual(turn["action"]["p_noise"] is None, n == 9)
                    self.assertIn(turn["action"]["id"], range(n * n + 1))
            self.assertFalse(result(await engine.request("status"))["pool_allocated"])
            imported = result(await engine.request("add_games", games=games))
            self.assertEqual(imported["accepted"], [1, 2, 3, 4])
            batches = [dict(board_size=n, batch_size=4, mini_batch_size=2, unroll=k) for n, k in [(9, 2), (19, 0)]]
            metrics = []
            result(await engine.request("train", steps=1, batches=batches, on_event=metrics.append))
            self.assertEqual(len(metrics), 1)
            metric = metrics[0]
            self.assertEqual(metric["model_step"], 1)
            self.assertEqual([b["min_policy_visits"] for b in metric["batches"]], [1, 8])
            for head, expected in [("policy", [6, 4]), ("value", [10, 4])]:
                self.assertEqual([b["heads"][head]["full"]["count"] for b in metric["batches"]], expected)
                self.assertEqual(metric["heads"][head]["full"]["count"], sum(expected))
            saved = result(await engine.request("save_and_quit"))
        async with open_engine(self.root, cfg, lambda *_: None) as engine:
            result(await engine.request("load_checkpoint", path=saved["path"]))
            for selection, size in [({"board_size": 19}, 19), ({}, 9)]:
                report = result(await engine.request("selfplay", games=1, **selection))
                self.assertEqual((report["board_size"], report["model_step"]), (size, 1))
                self.assertEqual(report["model_version"], metric["model_version"])
            result(await engine.request("save_and_quit"))
