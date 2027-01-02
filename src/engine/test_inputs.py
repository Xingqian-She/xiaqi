"""小模型协议用例的固定输入。"""

import tomllib
from pathlib import Path

from xiaqi.database.fixtures import TWO_PASSES


def settings(minimum=4):
    with Path("xiaqi/configs/small.toml").open("rb") as stream:
        value = tomllib.load(stream)
    value.pop("run")
    value.pop("plan")
    value["pool"]["min_train_windows"] = minimum
    return value


def game(id):
    return {**TWO_PASSES, "game_id": id}


def multi_settings():
    cfg = settings()
    cfg["pools"] = [
        dict(board_size=13, target_windows=3, min_train_windows=2),
        dict(board_size=9, **cfg.pop("pool")),
    ]
    return cfg
