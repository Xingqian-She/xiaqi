"""一次 selfplay 请求的完局交付和 PostgreSQL 提交核对。"""

from collections.abc import Callable

import psycopg

from ..database.records import Round
from ..database.store import GameStore
from ..engine.client import Message
from ..events import Elapsed
from ..experiment.config import game_rules
from ..resignation import Decision


class GameDelivery:
    """单一提交工作者按完局顺序核对本次请求的棋盘尺寸、权重步数和版本。

    使用已分配批次和已保留的请求号。options 来自 status.settings.by_size，decision 为开局前的整轮决策。
    构造时核对步数、版本和尺寸，不符抛 ValueError。逐盘核对规则和自动认输名单后独立提交，
    错误完局不写入，记录错误后继续排空本请求。finish 汇总报告异常。
    """

    def __init__(
        self,
        store: GameStore,
        step: int,
        log: Callable[[str, Message], None],
        turn: Round,
        serial: int,
        *,
        options: Message,
        version: str,
        decision: Decision | None = None,
    ) -> None:
        if (step, version) != (turn.step, turn.version):
            raise ValueError("采集批次与当前权重不符")
        if options["board_size"] != turn.board_size:
            raise ValueError("采集批次的 board_size 不符")
        self.rules = game_rules(options)
        self.decision = decision
        self.store = store
        self.turn, self.serial = turn, serial
        self.step, self.version, self.board_size = step, version, turn.board_size
        self.log = log
        self.timer = Elapsed()
        self.seconds = 0.
        self.received = 0
        self.ids: set[str] = set()
        self.committed: list[Message] = []
        self.reviews: list[tuple[Message, Message]] = []  # 已提交行及其独立诊断，绝不回填到经验池。
        self.errors: list[Message] = []
        self.fast_moves = self.slow_moves = 0

    def _check_identity(self, data: Message, version: str | None) -> None:
        """完局与最终回执都必须匹配采集起点，不接受缺失或浮点尺寸。"""
        size = data.get("board_size")
        if type(size) is not int or size != self.board_size:
            raise ValueError(f"board_size 不符，预期 {self.board_size}，收到 {size!r}")
        step = data.get("model_step")
        if type(step) is not int or step != self.step or version != self.version:
            raise ValueError("权重步数或版本与采集起点不符")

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
            self._check_identity(game, event.get("model_version"))
            index = event["opening_index"]
            if type(index) is not int or not 0 <= index < len(self.turn.missing):
                raise ValueError("开局序号错误")
            opening = self.turn.missing[index]
            identity.update(round_id=self.turn.id, opening=opening, collection_id=self.serial)
            if game_rules(game) != self.rules:
                raise ValueError(f"棋谱规则不符，预期 {self.rules}，收到 {game_rules(game)}")
            if self.decision:
                self.decision.check_ending(opening, game["end_reason"])
            game = {**game, "round_id": self.turn.id, "opening": opening, "collection_id": self.serial}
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
                review = {**event["review"], "index": opening}
                self.reviews.append((self.committed[-1], review))
            self.log(
                "committed",
                {
                    **identity,
                    "game_id": game_id,
                    "move_count": game["move_count"],
                    "end_reason": game["end_reason"],
                    "model_step": self.step,
                    "model_version": self.version,
                    "board_size": self.board_size,
                },
            )

    def finish(self, reply: Message) -> None:
        """核对实际完局与已交付事件；即使引擎成功退出，提交失败或待核实也会抛 RuntimeError。"""
        result = reply.get("result", {})
        timing = self.timer.measure(f"第 {self.turn.id} 批采棋")
        self.seconds = timing["seconds"]
        self.log(
            "collection",
            {
                "request_id": reply["request_id"],
                **result,
                **timing,
                "games_per_second": self.received / self.seconds,
                "received": self.received,
                "committed": len(self.committed),
                "fast_moves": self.fast_moves,
                "slow_moves": self.slow_moves,
                "errors": self.errors,
            },
        )
        try:
            self._check_identity(result, result.get("model_version"))
        except ValueError as exc:
            raise RuntimeError(f"采棋回执核对失败，{exc}") from exc
        if self.errors or result.get("completed_games") != self.received:
            raise RuntimeError(
                f"完局提交核对失败，已提交 {len(self.committed)} 盘，错误 {self.errors}，引擎回执 {reply}"
            )
