"""已提交棋谱的导入与启动回填。"""

import asyncio
from collections import Counter

from .database import GameStore
from .engine_client import EngineClient, Message, result
from .experiment import RunConfig


async def import_page(engine: EngineClient, page: list[Message]) -> Message:
    """核对每一个 ID 和拒绝明细，任一失败停止训练，返回实际留存状态。"""
    added = result(await engine.request("add_games", games=page))
    ids = added["accepted"] + added["duplicates"] + [r["game_id"] for r in added["rejected"]]
    if Counter(ids) != Counter(row["game_id"] for row in page):
        raise RuntimeError(f"导入回执与本页 ID 不符：{added}")
    if added["rejected"]:
        raise RuntimeError(f"棋谱复盘被拒绝：{added['rejected']}")
    return added["status"]


async def refill_from_database(
    engine: EngineClient, store: GameStore, config: RunConfig, stop: asyncio.Event | None = None
) -> Message:
    """从最新已提交页回填至容量目标，返回实际池状态。stop 在页间生效。"""
    target = config.engine_settings["pool"]["target_windows"]
    status = result(await engine.request("status"))["pool"]
    pages = store.pages(config.page_size)
    while status["window_count"] < target and not (stop and stop.is_set()):
        page = await asyncio.to_thread(next, pages, None)
        if not page or (stop and stop.is_set()):
            break
        status = await import_page(engine, page)
    return status
