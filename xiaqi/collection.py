"""一次 selfplay 请求的完局交付和 PostgreSQL 提交核对。"""

from collections.abc import Callable
from time import monotonic

import psycopg

from .database import GameStore, Round
from .engine_client import Message


class GameDelivery:
    """由单一提交工作者按完局顺序调用。逐盘独立提交，记录错误后继续排空本请求。"""

    def __init__(
        self,
        store: GameStore,
        step: int,
        log: Callable[[str, Message], None],
        turn: Round | None = None,
        serial: int | None = None,
    ) -> None:
        self.store = store
        self.turn, self.serial = turn, serial
        self.step = step
        self.log = log
        self.started = monotonic()
        self.seconds = 0.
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
        game = None
        try:
            if event["event"] != "game_finished":
                raise ValueError("采集收到未知事件")
            self.received += 1
            if not local_id or local_id in self.ids:
                raise ValueError("完局标识无效或重复")
            self.ids.add(local_id)
            game = event["game"]
            if self.turn:
                index = event["opening_index"]
                if (
                    type(index) is not int
                    or not 0 <= index < len(self.turn.missing)
                    or event["model_version"] != self.turn.version
                ):
                    raise ValueError("开局序号或权重版本错误")
                opening = self.turn.missing[index]
                game = {**game, "round_id": self.turn.id, "opening": opening, "collection_id": self.serial}
                identity.update(round_id=self.turn.id, opening=opening, collection_id=self.serial)
            if game["model_step"] != self.step:
                raise ValueError("完局权重步数与采集起点不符")
            self.fast_moves += event["fast_moves"]
            self.slow_moves += event["slow_moves"]
            game_id = self.store.append_game(game)
        except Exception as exc:
            status = (
                "unknown" if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)) else "failed"
            )
            item = {**identity, "status": status, "reason": str(exc)}
            if status == "unknown" and game and "round_id" in game:
                try:
                    found = self.store.resolve(game)
                    if found is not None:
                        item.update(status="committed_after_disconnect", game_id=found)
                        self.committed.append({**game, "game_id": found})
                except Exception as check:
                    item["verification_error"] = str(check)
            self.errors.append(item)
            self.log("commit_error", item)
        else:
            self.committed.append({**game, "game_id": game_id})
            if "review" in event:
                review = event["review"]
                if self.turn:
                    review = {**review, "index": opening}
                self.reviews.append((self.committed[-1], review))
            self.log(
                "committed",
                {
                    **identity,
                    "game_id": game_id,
                    "move_count": game["move_count"],
                    "end_reason": game["end_reason"],
                    "model_step": self.step,
                },
            )

    def finish(self, reply: Message) -> None:
        """核对实际完局与已交付事件；即使引擎成功退出，提交失败或待核实也会抛 RuntimeError。"""
        result = reply.get("result", {})
        elapsed = monotonic() - self.started
        self.seconds = elapsed
        self.log(
            "collection",
            {
                "request_id": reply["request_id"],
                **result,
                "seconds": elapsed,
                "games_per_second": self.received / elapsed,
                "received": self.received,
                "committed": len(self.committed),
                "fast_moves": self.fast_moves,
                "slow_moves": self.slow_moves,
                "errors": self.errors,
            },
        )
        if self.turn and result.get("model_version") != self.turn.version:
            raise RuntimeError("采棋回执模型版本不一致")
        if (
            self.errors
            or result.get("completed_games") != self.received
            or result.get("model_step") != self.step
        ):
            raise RuntimeError(
                f"完局提交核对失败，已提交 {len(self.committed)} 盘，错误 {self.errors}，引擎回执 {reply}"
            )
