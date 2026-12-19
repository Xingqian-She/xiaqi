"""两个实验的最新权重使用同一批开局换色对弈。双方使用确定性搜索，统一回传次数。"""

import argparse
import asyncio
import json
from statistics import fmean

from .engine_client import Message, result
from .evaluate import evaluation_engine, holdout_games
from .replay import replay


async def match(left: str, right: str, holdout: str, pairs: int, plies: int, budget: int) -> Message:
    """从留出棋谱提取互异开局，每个开局各执黑白一次。返回左方视角的胜负、净分和实走动作。

    两个实验同时装载，双方规则须一致且与开局棋谱同尺寸。每局返回 board_size。
    棋谱不足、开局已终局、预算非正或身份不一致会报错。
    """
    if len({left, right, holdout}) != 3 or min(pairs, plies, budget) < 1:
        raise ValueError("需要三个独立实验，配对数、开局手数和预算均须为正")
    openings = {}
    for game in replay(holdout_games(holdout, 4 * pairs)):
        if len(game["moves"]) > plies:
            moves = tuple(m["id"] for m in game["moves"][:plies])
            openings.setdefault((game["board_size"], moves), game["game_id"])
            if len(openings) == pairs:
                break
    if len(openings) < pairs:
        raise ValueError("留出实验互异开局不足")
    games = []
    async with evaluation_engine(left) as (a, sa, ca), evaluation_engine(right) as (b, sb, cb):
        size = ca["board_size"]
        if size != cb["board_size"] or any(n != size for n, _ in openings):
            raise ValueError("board_size 不符，双方实验和全部开局棋谱须同尺寸")
        if any(ca.get(k) != cb.get(k) for k in ("komi", "max_moves")):
            raise ValueError("两个实验须使用相同的贴目和手数上限设置")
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
    return dict(left=left, right=right, snapshots=[sa.snapshot_id, sb.snapshot_id], holdout=holdout,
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
    print(json.dumps(asyncio.run(match(**vars(parser.parse_args()))), allow_nan=False))
