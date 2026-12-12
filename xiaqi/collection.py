"""一次 selfplay 请求的完局交付和 PostgreSQL 提交核对。"""

from collections.abc import Callable
from time import monotonic

import psycopg

from .database import GameStore
from .engine_client import Message


class GameDelivery:
    """在引擎 reader 的事件循环中同步使用。逐盘独立提交，记录错误后继续排空本请求。"""

    def __init__(self, store: GameStore, step: int, log: Callable[[str, Message], None]) -> None:
        self.store = store
        self.step = step
        self.log = log
        self.started = monotonic()
        self.received = 0
        self.ids: set[str] = set()
        self.committed: list[Message] = []
        self.reviews: list[tuple[Message, Message]] = []  # 已提交行及其独立诊断，绝不回填到经验池。
        self.errors: list[Message] = []
        self.fast_moves = self.slow_moves = 0

    def receive(self, event: Message) -> None:
        """处理 game_finished；成功 COMMIT 后才公布 game_id，连接故障标记为待核实。"""
        local_id = event.get("local_game_id")
        identity = {"request_id": event["request_id"], "local_game_id": local_id}
        try:
            if event["event"] != "game_finished":
                raise ValueError("采集收到未知事件")
            self.received += 1
            if not local_id or local_id in self.ids:
                raise ValueError("完局标识无效或重复")
            self.ids.add(local_id)
            game = event["game"]
            if game["model_step"] != self.step:
                raise ValueError("完局权重步数与采集起点不符")
            self.fast_moves += event["fast_moves"]
            self.slow_moves += event["slow_moves"]
            game_id = self.store.append_game(game)
        except Exception as exc:
            status = "unknown" if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)) else "failed"
            item = {**identity, "status": status, "reason": str(exc)}
            self.errors.append(item)
            self.log("commit_error", item)
        else:
            self.committed.append({**game, "game_id": game_id})
            if "review" in event:
                self.reviews.append((self.committed[-1], event["review"]))
            self.log("committed", {**identity, "game_id": game_id, "move_count": game["move_count"],
                                   "end_reason": game["end_reason"], "model_step": self.step})

    def finish(self, reply: Message) -> None:
        """核对实际完局与已交付事件；即使引擎成功退出，提交失败或待核实也会抛 RuntimeError。"""
        result = reply.get("result", {})
        elapsed = monotonic() - self.started
        self.log("collection", {"request_id": reply["request_id"], **result, "seconds": elapsed,
                                "games_per_second": self.received / elapsed, "received": self.received,
                                "committed": len(self.committed), "fast_moves": self.fast_moves,
                                "slow_moves": self.slow_moves, "errors": self.errors})
        if self.errors or result.get("completed_games") != self.received or result.get("model_step") != self.step:
            raise RuntimeError(f"完局提交核对失败，已提交 {len(self.committed)} 盘，错误 {self.errors}，引擎回执 {reply}")
