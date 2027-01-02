"""同一个实验库、真实引擎和 CPU 小模型的多池回填验收。"""

import asyncio
from dataclasses import replace
from pathlib import Path

from ..database.fixtures import TWO_PASSES
from ..database.store import open_database
from ..engine.client import open_engine, result
from ..experiment.checkpoints import load
from ..experiment.files import locked_experiment, read_config
from ..test_support import ExperimentCase
from .refill import import_page, refill_from_database


def resignation(size: int, count: int) -> dict:
    """从 A1 开始顺次落子，下一位认输。各手的访问候选包含本尺寸的 pass。"""
    return dict(
        TWO_PASSES, model_step=0, board_size=size, max_moves=6, move_count=count,
        end_reason="resignation", black_result=1 if count % 2 else -1,
        record_text="\n".join(f"{t} {t}:3 {size * size}:1" for t in range(count)),
    )


class PoolTest(ExperimentCase):
    def setUp(self):
        super().setUp()
        template = Path("xiaqi/configs/small.toml").read_text()
        # 有意把训练池放在中间。辅助池的容量允许小于训练批量。
        config = template.replace("[pool]", """[[pools]]
board_size = 13
target_windows = 3
min_train_windows = 2

[[pools]]
board_size = 9""") + """
[[pools]]
board_size = 19
target_windows = 8
min_train_windows = 4
"""
        path = self.runs / "three.toml"
        path.write_text(config)
        self.run_cli("new", "go", "--config", str(path), "--init-only")
        self.config = read_config(self.root, new=False)

    def test_interleaved_eviction_and_restarts_with_different_page_sizes(self):
        # 19 路的唯一非空棋谱最旧。只看 9 路容量会过早结束回填。
        a, b, c, d, e, f, g = self.seed(
            resignation(19, 2), resignation(9, 4), resignation(13, 2), resignation(19, 0),
            resignation(13, 2), resignation(9, 4), resignation(13, 3),
        )
        expected = {9: [(b, 4), (f, 4)], 13: [(g, 3)], 19: [(a, 2), (d, 0)]}

        async def exercise(page_size):
            with locked_experiment("go", runs=self.runs) as exp, open_database(exp) as store:
                cfg = self.config
                async with open_engine(
                    exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd
                ) as engine:
                    await load(engine, exp.root, cfg, self.snapshot, collect=False)

                    async def retained():
                        state = result(await engine.request("status", include_games=True))
                        return {
                            p["board_size"]: [(row["game_id"], row["move_count"]) for row in p["games"]]
                            for p in state["pools"]
                        }

                    if page_size is None:
                        rows = {row["game_id"]: row for page in store.pages(2) for row in page}
                        await import_page(engine, [rows[i] for i in (a, b, c, d, e, f)])
                        self.assertEqual(await retained(), {**expected, 13: [(c, 2), (e, 2)]})
                        states = await import_page(engine, [rows[g]])
                        self.assertEqual(await retained(), expected)
                        result(await engine.request("unload_replay_buffer"))
                        shuffled = await import_page(engine, [rows[i] for i in (g, f, a, c, b, d, e, g)])
                        self.assertEqual(shuffled, states)
                    else:
                        states = await refill_from_database(engine, store, replace(cfg, page_size=page_size))
                    self.assertEqual(await retained(), expected)
                    self.assertEqual(
                        {n: (p["window_count"], p["ready"]) for n, p in states.items()},
                        {9: (8, True), 13: (3, True), 19: (2, False)},
                    )
                    result(await engine.request("save_and_quit"))
                    return states

        direct = asyncio.run(exercise(None))
        for size in (1, 2, 10):
            with self.subTest(page_size=size):
                self.assertEqual(asyncio.run(exercise(size)), direct)
        self.run_cli("resume", "go", "--mode", "train", "--steps", "1")
        self.assertEqual(self.snapshot.model_step, 1)

    def test_refill_stops_at_all_targets_not_at_readiness_or_end_of_table(self):
        # 每页两盘。第二页末三个池都已就绪，但 19 路只有 4 个起点，仍需读第三页。
        ids = self.seed(
            resignation(9, 1), resignation(13, 1), resignation(19, 4), resignation(9, 4),
            resignation(19, 4), resignation(9, 4), resignation(13, 3),
        )
        self.run_cli("resume", "go", "--mode", "train", "--steps", "1")
        sends = [m["game_ids"] for m in self.last_run() if m.get("command") == "add_games"]
        self.assertEqual(sends, [ids[6:4:-1], ids[4:2:-1], ids[2:0:-1]])

    def test_shortage_in_training_pool_is_not_filled_by_other_boards(self):
        self.seed(resignation(13, 3), resignation(9, 2), resignation(19, 4))
        error = self.run_cli("resume", "go", "--mode", "train", "--steps", "1", ok=False)
        self.assertIn("9 路开训还缺 2 个起点", error)
        self.assertEqual(self.snapshot.model_step, 0)
        self.run_cli("resume", "go", "--mode", "mixed", "--steps", "1")
        self.assertEqual(self.snapshot.model_step, 1)
        sends = [m for m in self.last_run() if m["kind"] == "send" and m["command"] in {"selfplay", "train"}]
        collect, train = sends
        self.assertEqual((collect["command"], collect["board_size"]), ("selfplay", 9))
        self.assertEqual((train["command"], train["batches"][0]["board_size"]), ("train", 9))

    def test_unconfigured_size_in_a_mixed_page_prevents_updates(self):
        _, invalid, _ = self.seed(resignation(9, 4), resignation(11, 2), resignation(13, 3))
        error = self.run_cli("resume", "go", "--mode", "train", "--steps", "1", ok=False)
        self.assertIn(f"'game_id': {invalid}", error)
        self.assertIn("board_size: 11", error)
        self.assertFalse(any(m.get("command") == "train" for m in self.last_run()))
        self.assertEqual(self.snapshot.model_step, 0)
