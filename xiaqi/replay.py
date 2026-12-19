"""复盘、评测和基准测试共用的棋谱读取接口。"""

import json
import os
import subprocess
from pathlib import Path

from .engine_client import DEFAULT_ENGINE, Message


def replay(games: list[Message]) -> list[Message]:
    """按输入顺序复盘已提交的棋谱。可混排 9 至 19 路的奇数方盘，每行须给出 board_size 和实际 max_moves。

    每盘返回 game_id、board_size、跳过 I 的 columns、T+1 个 boards 和 players、T 个 moves，
    以及终局原因 end_reason、黑方胜负 black_result 和净目 black_margin（认输为 None）。
    每帧按从 A1 起的动作编号排列 N² 个字符（.、B、W）。
    moves 中的 id、vertex、total、selected 分别是实走编号、
    本盘 GTP 坐标、总访问次数和实走访问次数。调用无模型的 xiaqi_replay，不改输入，不打开数据库。
    任一棋谱校验失败时整批抛 ValueError，无法启动或超时分别抛 OSError 或 subprocess.TimeoutExpired。
    """
    engine = Path(os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE))
    binary = os.environ.get("XIAQI_REPLAY", str(engine.with_name("xiaqi_replay")))
    result = subprocess.run([binary], input=json.dumps(games, allow_nan=False), capture_output=True,
                            text=True, encoding="utf-8", timeout=30, start_new_session=True)
    if result.returncode:
        raise ValueError(f"棋谱复盘失败 {result.stderr.strip()}")
    return json.loads(result.stdout)
