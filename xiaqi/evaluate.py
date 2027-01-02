"""在独立实验的完整棋谱上评估最新快照。按落子前局面统计胜负预测误差。"""

import argparse
import asyncio
import json
from statistics import fmean

from .engine.client import Message, result
from .experiment.holdout import evaluation_engine, holdout_games


def summarize(rows: list[Message]) -> Message:
    """按实走根等权，返回局面数和胜负 Brier 分数。和棋按半胜折算，空输入抛 ValueError。"""
    if not rows:
        raise ValueError("没有可评估的实走根")
    return {"roots": len(rows), "value_brier": fmean(((r["v"] - r["target"]) / 2) ** 2 for r in rows)}


async def evaluate(name: str, holdout: str, games: int, *, diagnostic: bool = False) -> Message:
    """从另一实验按整盘逐根评估同一份快照。默认拒绝整盘重叠与同尺寸规则冲突，诊断显式标记。"""
    if name == holdout:
        raise ValueError("请使用独立留出实验")
    sample = await holdout_games(holdout, games)
    async with evaluation_engine(name, sample, diagnostic=diagnostic) as (engine, model):
        rows = []
        for game in sample.records:
            rows.extend(result(await engine.request("value_probe", game=game))["rows"])
        return dict(experiment=name, step=model["step"], snapshot_id=model["snapshot_id"], holdout=holdout,
                    mode="diagnostic" if diagnostic else "holdout", model=model, source=sample.source,
                    game_ids=sample.source["game_ids"], **summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("holdout")
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--diagnostic", action="store_true", help="允许重叠或规则不同的诊断，不作为独立评测")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(**vars(args))), allow_nan=False, indent=2))
