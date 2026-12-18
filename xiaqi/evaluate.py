"""在独立实验的完整棋谱上评估最新快照。按落子前局面统计胜负预测误差。"""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import islice
from statistics import fmean

from .checkpoints import Snapshot, latest, load
from .database import open_database
from .engine_client import EngineClient, Message, open_engine, result
from .experiment import locked_experiment, read_config


def summarize(rows: list[Message]) -> Message:
    """按实走根等权，返回局面数和胜负 Brier 分数。和棋按半胜折算，空输入抛 ValueError。"""
    if not rows:
        raise ValueError("没有可评估的实走根")
    return {"roots": len(rows), "value_brier": fmean(((r["v"] - r["target"]) / 2) ** 2 for r in rows)}


def holdout_games(name: str, games: int) -> list[Message]:
    """从空闲留出实验按新到旧至多取 games 盘，只读已提交记录。"""
    if games < 1:
        raise ValueError("盘数必须为正")
    with locked_experiment(name) as source:
        read_config(source.root, new=False)
        with open_database(source) as store:
            return list(islice((g for page in store.pages(64) for g in page), games))


@asynccontextmanager
async def evaluation_engine(name: str) -> AsyncIterator[tuple[EngineClient, Snapshot, Message]]:
    """核对并加载空闲实验的最新权重，返回上下文内可用的引擎、快照及自对弈配置。"""
    with locked_experiment(name) as exp:
        cfg = read_config(exp.root, new=False)
        snap = latest(exp.root, cfg)
        async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
            await load(engine, exp.root, cfg, snap, collect=True)
            yield engine, snap, cfg.engine_settings["selfplay"]
            result(await engine.request("save_and_quit"))


async def evaluate(name: str, holdout: str, games: int) -> Message:
    """验证另一实验的完整棋谱，逐根评估同一份快照。留出集由调用方独立采集并冻结。"""
    if name == holdout:
        raise ValueError("请使用独立留出实验")
    records = holdout_games(holdout, games)
    async with evaluation_engine(name) as (engine, snap, _):
        rows = []
        for game in records:
            rows.extend(result(await engine.request("value_probe", game=game))["rows"])
        return dict(experiment=name, step=snap.model_step, snapshot_id=snap.snapshot_id, holdout=holdout,
                    game_ids=[r["game_id"] for r in records], **summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("holdout")
    parser.add_argument("--games", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.name, args.holdout, args.games)), allow_nan=False, indent=2))
