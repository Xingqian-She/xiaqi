"""一个引擎业务请求的完整生命周期。控制命令只在这里与业务并发。"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .checkpoints import Saves, check_space
from .collection import GameDelivery
from .database import GameStore, Round
from .engine_client import Message, result
from .events import EventLog, warn
from .metrics import TrainingWriter
from .schedule import Budget, RunSummary
from .viewer.archive import RoundPublisher


class Tasks:
    """单事件循环，串行业务请求。等待期间允许到期保存及一次安全停止。"""

    def __init__(
        self,
        saves: Saves,
        budget: Budget,
        summary: RunSummary,
        log: EventLog,
        writer: TrainingWriter,
        publisher: RoundPublisher,
    ) -> None:
        self.saves, self.budget, self.summary = saves, budget, summary
        self.log, self.writer, self.publisher = log, writer, publisher
        self.engine = saves.engine
        self.version = saves.current.model_version
        self.progress: dict[str, int] | None = None

    @property
    def dirty(self) -> bool:
        return self.version != self.saves.current.model_version

    async def save(self, *, quit: bool = False) -> Message:
        """对照最后一次已确认的更新，发布周期或退出恢复点。"""
        return await self.saves.save(
            quit=quit, expected_step=self.summary.step, expected_version=self.version, progress=self.progress
        )

    async def periodic(self) -> None:
        """到期后按完整步保存。采棋时模型不变，可在引擎推进批之间执行。"""
        if self.budget.saving_in(self.dirty) == 0:
            await self.save()
            self.budget.saved()
            self.writer.flush()

    async def _business(self, command: str, receive: Callable[[Message], None], **args: Any) -> Message:
        job = asyncio.create_task(self.engine.request(command, on_event=receive, **args))
        stopping = asyncio.create_task(self.budget.stop.wait())
        try:
            while not job.done():
                timeout = self.budget.saving_in(self.dirty) if command == "selfplay" else None
                await asyncio.wait((job, stopping), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if job.done():
                    break
                if self.budget.finished():
                    result(await self.engine.request("stop_task"))
                    break
                await self.periodic()
            return await job
        except Exception:
            if not job.done():
                try:
                    result(await self.engine.request("stop_task"))
                finally:
                    await asyncio.gather(job, return_exceptions=True)
            raise
        finally:
            stopping.cancel()
            await asyncio.gather(stopping, return_exceptions=True)

    async def export(self) -> None:
        """归档失败只影响收藏。断管等通信故障仍传播。"""
        try:
            check_space(self.saves.root, self.saves.config, self.saves.current, archive=True)
        except (OSError, RuntimeError) as exc:
            warn(f"为完整检查点保留空间，跳过第 {self.summary.step} 步归档：{exc}")
            self.log.write("archive_error", {"message": str(exc), "model_step": self.summary.step})
            return
        reply = await self.engine.request("export_weights")
        if reply["ok"]:
            self.log.write("archive", reply["result"])
        else:
            warn(f"历史权重导出失败：{reply['error']}")
            self.log.write("archive_error", reply["error"])

    async def train(self, progress: dict[str, int]) -> bool:
        """一次完整更新，核对实际指标、权重身份与步数，更新成功后才递增目标计数。"""
        events = []
        reply = await self._business("train", events.append, steps=1, progress=progress)
        if self._interrupted(reply) and reply["result"]["completed_steps"] == 0 and not events:
            return False
        state = result(reply)
        step = self.summary.step + 1
        if (
            state["completed_steps"] != 1
            or state["model_step"] != step
            or len(events) != 1
            or events[0].get("event") != "train_metrics"
            or events[0]["model_step"] != step
        ):
            raise RuntimeError(f"训练更新回执不一致：{reply}")
        version = events[0]["model_version"]
        if not version or version == self.version:
            raise RuntimeError("完整更新未产生新权重版本")
        self.summary.step = step
        self.version = version
        self.progress = dict(progress)
        self.budget.completed += 1
        try:
            self.writer.record(events[0])
        except Exception as exc:
            warn(f"TensorBoard 指标交付失败：{exc}")
        interval = self.saves.config.archive_interval_steps
        if interval and step % interval == 0:
            await self.export()
        return True

    def _interrupted(self, reply: Message) -> bool:
        return self.budget.stop.is_set() and reply.get("error", {}).get("code") == "interrupted"

    async def collect(self, store: GameStore, turn: Round) -> list[Message]:
        """按开局序号补齐本轮。单工作者串行提交已交付完局，排空且核对后归还数据库。"""
        serial = store.reserve(turn.id)
        if self.budget.finished():
            return []
        selected = [i for i, slot in enumerate(turn.missing) if slot in turn.selected]
        self.log.write(
            "collection_seed", {"collection_id": serial, "round_id": turn.id, "version": turn.version}
        )
        delivery = GameDelivery(store, turn.step, self.log.write, turn, serial)
        # 请求本身限制事件数。读取协程不等待磁盘或数据库，提交失败也要排空在途消息。
        queue: asyncio.Queue[Message | None] = asyncio.Queue(len(turn.missing) + 1)

        async def commit() -> None:
            while (event := await queue.get()) is not None:
                await asyncio.to_thread(delivery.receive, event)
                if delivery.errors:
                    self.budget.request_stop("棋谱提交失败")

        worker = asyncio.create_task(commit())
        try:
            reply = await self._business(
                "selfplay",
                queue.put_nowait,
                games=len(turn.missing),
                collection_id=serial,
                partial_round=len(turn.missing) < turn.target,
                review_games=selected,
                trial_resign=True,
            )
        finally:
            await queue.put(None)
            await worker
            self.summary.committed += len(delivery.committed)
            self.summary.finished_games += delivery.received
            self.summary.started_games += delivery.received  # 无最终回执时只能确认已完局的盘数。
        stats = reply.get("result", {})
        started = stats.get("started_games", delivery.received)
        if not delivery.received <= started <= len(turn.missing):
            raise RuntimeError("引擎开局数与完局数不符")
        self.summary.started_games += started - delivery.received
        if not self._interrupted(reply):
            result(reply)
        delivery.finish(reply)
        if not self._interrupted(reply) and delivery.received != len(turn.missing):
            raise RuntimeError("完整采棋请求数量不符")
        if self.budget.limits.mode == "collect":
            self.budget.completed += len(delivery.committed)
        try:
            file = None if self.dirty else Path(self.saves.current.path)
            await self.publisher.submit(
                turn.id,
                turn.step,
                stats,
                turn.selected,
                delivery.reviews,
                file,
                target=turn.target,
                mixed=self.budget.limits.mode == "mixed",
            )
        except Exception as exc:
            warn(f"复盘交付失败：{exc}")
        return delivery.committed
