"""两个实验的最新权重使用同一批开局换色对弈。双方使用确定性搜索，统一回传次数。"""

import argparse
import asyncio
import json
from statistics import fmean

from .engine.client import Message, result
from .experiment.holdout import evaluation_engine, holdout_games


async def match(left: str, right: str, holdout: str, pairs: int, plies: int, budget: int,
                *, diagnostic: bool = False) -> Message:
    """从留出棋谱提取互异开局，每个开局各执黑白一次。返回左方视角的胜负、净分和实走动作。

    两个实验同时装载，双方规则须与开局棋谱一致。diagnostic 仅放行整盘重叠。每局返回 board_size。
    仅检查最近 4 × pairs 盘，要求实走手数大于 plies，再按尺寸和前缀去重。
    候选不足、预算非正、模型实验身份相同或双方与开局尺寸不符时抛 ValueError。
    """
    if len({left, right, holdout}) != 3 or min(pairs, plies, budget) < 1:
        raise ValueError("需要三个独立实验，配对数、开局手数和预算均须为正")
    openings = {}
    sample = await holdout_games(holdout, 4 * pairs)
    for game in sample.records:
        actions = sample.actions[game["game_id"]]
        if len(actions) > plies:
            moves = actions[:plies]
            openings.setdefault((game["board_size"], moves), game["game_id"])
            if len(openings) == pairs:
                break
    if len(openings) < pairs:
        raise ValueError("留出实验互异开局不足")
    sample = sample.select(list(openings.values()))
    games = []
    async with (evaluation_engine(left, sample, diagnostic=diagnostic) as (a, ca),
                evaluation_engine(right, sample, diagnostic=diagnostic) as (b, cb)):
        if ca["experiment_id"] == cb["experiment_id"]:
            raise ValueError("双方实验身份相同")
        size = ca["board_size"]
        if size != cb["board_size"] or any(n != size for n, _ in openings):
            raise ValueError("board_size 不符，双方实验和全部开局棋谱须同尺寸")
        if ca["rule_conflicts"] or cb["rule_conflicts"]:
            raise ValueError("双方和开局棋谱的贴目、手数上限和劫规则须一致")
        for (_, opening), game_id in openings.items():
            for black, white, sign in ((a, b, 1), (b, a, -1)):
                prefix = list(opening)
                while True:
                    engine = white if len(prefix) % 2 else black
                    move = result(await engine.request("eval_move", board_size=size, prefix=prefix, budget=budget))
                    if move["board_size"] != size:
                        raise RuntimeError("eval_move 返回的 board_size 与开局不符")
                    prefix.append(move["action"])
                    if move["terminal"]:
                        games.append(dict(game_id=game_id, board_size=size, left_black=sign == 1, moves=prefix,
                                          margin=sign*move["black_margin"], outcome=sign*move["black_result"]))
                        break
    return dict(left=left, right=right, snapshots=[ca["snapshot_id"], cb["snapshot_id"]], holdout=holdout,
                mode="diagnostic" if diagnostic else "holdout", models=[ca, cb], source=sample.source,
                budget=budget, plies=plies, pairs=pairs, games=games,
                win_half=fmean((g["outcome"]+1)/2 for g in games), mean_margin=fmean(g["margin"] for g in games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("holdout")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--plies", type=int, default=6)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--diagnostic", action="store_true", help="允许重叠开局来源，仅作诊断")
    print(json.dumps(asyncio.run(match(**vars(parser.parse_args()))), allow_nan=False))
