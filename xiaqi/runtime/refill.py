"""已提交棋谱的导入与启动回填。"""

import asyncio
from collections import Counter
from typing import TypedDict

from ..database.store import GameStore
from ..engine.client import EngineClient, Message, result
from ..experiment.config import RunConfig


class PoolState(TypedDict):
    """单个尺寸的留存快照。ready 只表示达到开训门槛，整批抽样仍需足够的起点。"""

    board_size: int
    target_windows: int
    min_train_windows: int
    game_count: int
    window_count: int
    ready: bool


PoolStates = dict[int, PoolState]


def _states(reply: Message) -> PoolStates:
    """将 status 或 add_games 的各池快照按整数边长索引。"""
    return {state["board_size"]: state for state in reply["pools"]}


async def import_page(engine: EngineClient, page: list[Message]) -> PoolStates:
    """导入可混排尺寸的已提交整盘，返回按边长索引的全部池状态。

    回执 ID 不符或有拒绝项时抛 RuntimeError 阻止训练。同页成功项已入池，重送仍按 ID 去重。
    """
    added = result(await engine.request("add_games", games=page))
    ids = added["accepted"] + added["duplicates"] + [r["game_id"] for r in added["rejected"]]
    if Counter(ids) != Counter(row["game_id"] for row in page):
        raise RuntimeError(f"导入回执与本页 ID 不符：{added}")
    if added["rejected"]:
        raise RuntimeError(f"棋谱复盘被拒绝：{added['rejected']}")
    return _states(added)


async def refill_from_database(
    engine: EngineClient, store: GameStore, config: RunConfig, stop: asyncio.Event | None = None
) -> PoolStates:
    """从最新已提交整盘降序回填，所有池各自达到容量目标或读尽即止，返回按边长索引的状态。

    用于空池或已回填最新若干页的池。独占借用 store，逐页等待引擎核验，失败沿用 import_page。
    stop 在页间生效，允许返回未达目标的池。是否开训由调用方另查当前训练池。
    """
    specs = config.pools
    states = _states(result(await engine.request("status")))
    pages = store.pages(config.page_size)
    while any(states[n]["window_count"] < spec["target_windows"] for n, spec in specs.items()):
        if stop and stop.is_set():
            break
        page = await asyncio.to_thread(next, pages, None)
        if not page or (stop and stop.is_set()):
            break
        states = await import_page(engine, page)
    return states
