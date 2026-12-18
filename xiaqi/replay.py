"""复盘、评测和基准测试共用的棋谱读取接口。"""

import json
import os
import subprocess
from pathlib import Path

from .engine_client import DEFAULT_ENGINE, Message


def replay(games: list[Message]) -> list[Message]:
    """按输入顺序复盘已提交的棋谱，返回每盘 T+1 个盘面与执子方、T 个动作和黑方净目数。

    认输局的净目数为空。调用无模型的 xiaqi_replay，不改输入，不打开数据库。
    棋谱校验失败抛 ValueError，无法启动或超时分别抛 OSError 或 subprocess.TimeoutExpired。
    """
    engine = Path(os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE))
    binary = os.environ.get("XIAQI_REPLAY", str(engine.with_name("xiaqi_replay")))
    result = subprocess.run([binary], input=json.dumps(games, allow_nan=False), capture_output=True,
                            text=True, encoding="utf-8", timeout=30, start_new_session=True)
    if result.returncode:
        raise ValueError(f"棋谱复盘失败 {result.stderr.strip()}")
    return json.loads(result.stdout)
