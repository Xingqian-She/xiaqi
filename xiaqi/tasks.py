"""一个引擎业务请求的完整生命周期。控制命令只在这里与业务并发。"""

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .backup.bundle import write_bundle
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
        backup_dump: Callable[[Path], None] | None = None,
    ) -> None:
        self.saves, self.budget, self.summary = saves, budget, summary
        self.log, self.writer, self.publisher = log, writer, publisher
        self.engine = saves.engine
        self.version = saves.current.model_version
        self.progress: dict[str, int] | None = None
        self._previous_rate: float | None = None
        self.backup_dump = backup_dump
        self._backed_up: tuple[str, int, int] | None = None
        self._inflight_commits = 0
        self._completed_requests = 0
        self._archived: str | None = None

    @property
    def dirty(self) -> bool:
        return self.version != self.saves.current.model_version

    async def save(self, *, quit: bool = False) -> Message:
        """对照最后一次已确认的更新，发布周期或退出恢复点。"""
        return await self.saves.save(
            quit=quit, expected_step=self.summary.step, expected_version=self.version, progress=self.progress
        )

    async def backup(self) -> None:
        """在工作盘发布独立备份，等待本地校验，不等待网盘。未更新模型也可能多出新棋谱。"""
        if self.backup_dump is None:
            return
        current, root = self.saves.current, self.saves.root
        mark = (current.snapshot_id, self.summary.committed + self._inflight_commits, self._completed_requests)
        if mark == self._backed_up:
            return
        await self.publisher.drain()
        path = await asyncio.to_thread(write_bundle, root, current, self.backup_dump)
        self._backed_up = mark
        self.log.write("backup", {"path": str(path.relative_to(root)), "step": current.model_step})
        print(f"工作盘备份完成 {path.name}", flush=True)

    async def periodic(self) -> None:
        """到期后按完整步保存。采棋时模型不变，可在引擎推进批之间执行。"""
        if self.budget.saving_in(self.dirty or self.backup_dump is not None) == 0:
            if self.dirty:
                await self.save()
            self.writer.flush()
            if self.backup_dump is not None:
                await self.backup()
                await self.export()
            self.budget.saved()

    async def _business(self, command: str, receive: Callable[[Message], None], **args: Any) -> Message:
        job = asyncio.create_task(self.engine.request(command, on_event=receive, **args))
        stopping = asyncio.create_task(self.budget.stop.wait())
        try:
            while not job.done():
                timeout = self.budget.saving_in(self.dirty or self.backup_dump is not None) if command == "selfplay" else None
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
        if self._archived == self.version:
            return
        try:
            check_space(self.saves.root, self.saves.config, self.saves.current, archive=True)
            if self.backup_dump is not None:
                size = (self.saves.root / self.saves.current.path).stat().st_size
                if shutil.disk_usage(self.saves.root).free < 3 * size + (512 << 20):
                    raise RuntimeError("需保留工作盘备份空间")
        except (OSError, RuntimeError) as exc:
            warn(f"为完整检查点保留空间，跳过第 {self.summary.step} 步归档：{exc}")
            self.log.write("archive_error", {"message": str(exc), "model_step": self.summary.step})
            return
        reply = await self.engine.request("export_weights", reuse=True)
        if reply["ok"]:
            if (reply["result"]["model_version"] != self.version or not reply["result"]["weights_only"]
                    or reply["result"]["model_step"] != self.summary.step):
                raise RuntimeError("导出权重版本不符")
            self._archived = self.version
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
        heads = events[0]["heads"]
        value_count = heads["value"]["full"]["count"]
        if value_count:
            self.log.write("score_coverage", {"model_step": step,
                           "fraction": heads["score_pdf"]["full"]["count"] / value_count})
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

    def _collection_health(self, turn: Round, stats: Message, delivery: GameDelivery) -> None:
        """逐请求统计缓存和吞吐。仅比较满并发的完整轮次，避免把补采尾盘当成性能下降。"""
        options = self.saves.config.engine_settings["selfplay"]
        cache = stats["encoder_cache"]
        if not delivery.committed:
            return
        hits = cache["hits"] / max(1, cache["requests"])
        rate = sum(g["move_count"] for g in delivery.committed) / max(delivery.seconds, 1e-6)
        full = len(delivery.committed) == turn.target >= options.get("parallel_games", 32)
        problems = []
        if options.get("encoder_cache_bytes", 1):
            if cache["limit_bytes"] == 0:
                problems.append("Encoder 缓存可用额度为零")
            elif full and cache["requests"] >= 10000 and hits < .5:
                problems.append("Encoder 命中率低于 50%")
        if full and self._previous_rate and rate < .5 * self._previous_rate:
            problems.append("每秒实走手数低于上个完整轮次的一半")
        if full:
            self._previous_rate = rate
        resigned = sum(g["end_reason"] == "resignation" for g in delivery.committed)
        self.log.write("collection_health", dict(round_id=turn.id, model_step=turn.step,
                       encoder_bytes=cache["limit_bytes"], hit_rate=hits, moves_per_second=rate,
                       resigned=resigned, games=len(delivery.committed),
                       resign_rate=resigned / len(delivery.committed), warnings=problems))
        if problems or self.saves.config.resign_policy == "auto_v1":
            warn(f"第 {turn.id} 轮 Step {turn.step}，Encoder 上限 {cache['limit_bytes']} B，命中 {hits:.1%}，"
                 f"{rate:.2f} 手/s，认输 {resigned}/{len(delivery.committed)} 盘。{'，'.join(problems)}")

    async def collect(self, store: GameStore, turn: Round) -> list[Message]:
        """按开局序号补齐本轮。单工作者串行提交已交付完局，排空且核对后归还数据库。"""
        config = self.saves.config
        decision = store.resignation(turn, auto=config.resign_policy == "auto_v1")
        overrides = decision.request(turn.missing, turn.target) if decision else {}
        if decision:
            self.log.write("resign_decision", {"round_id": turn.id, **decision.fields()})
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
                self._inflight_commits = len(delivery.committed)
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
                **overrides,
            )
        finally:
            await queue.put(None)
            await worker
            self.summary.committed += len(delivery.committed)
            self._inflight_commits = 0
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
        if decision and delivery.committed:
            store.record_trials(turn, decision, stats["resignation"], delivery.committed)
        self._completed_requests += 1
        self._collection_health(turn, stats, delivery)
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
