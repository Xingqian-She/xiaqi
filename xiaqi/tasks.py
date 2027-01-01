"""一个引擎业务请求的完整生命周期。控制命令只在这里与业务并发。"""

import asyncio
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .checkpoints import ModelState, Saves, check_space
from .collection import GameDelivery
from .database import GameStore, Round
from .engine_client import Message, result
from .events import EventLog, warn
from .metrics import TrainingWriter
from .plan import NextUpdate
from .schedule import Budget, RunSummary
from .viewer.archive import RoundPublisher


def cache_warning(cache: Message) -> str | None:
    """列出固定池回退和启用 H₀ 后每盘不足一行的原因。主动关闭不告警。"""
    problems = []
    fixed = cache["fixed"]
    if fixed["fallback_reason"]:
        reason = {"insufficient_free_memory": "扣除预留后显存不足",
                  "fixed_pool_allocation_failed": "显存分配失败"}[fixed["fallback_reason"]]
        label = "根投影缓存" if fixed["requested"] == "root_projection" else "分支缓存"
        problems.append(f"{label}需 {fixed['required_bytes']} B，{reason}，已退回完整前缀")
    if cache["configured_bytes"] and not cache["rows_per_slot"]:
        if not cache["limit_bytes"]:
            problems.append("扣除安全余量后 Encoder 缓存可用额度为零")
        else:
            problems.append(f"Encoder 缓存上限 {cache['limit_bytes']} B 分给 {cache['slots']} 盘后，每盘不足一行 {cache['row_bytes']} B")
    return "，".join(problems) or None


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
        by_size: dict[str, Message],
    ) -> None:
        self.saves, self.budget, self.summary = saves, budget, summary
        self.log, self.writer, self.publisher = log, writer, publisher
        self.engine = saves.engine
        self.by_size = by_size
        self._previous_rate: dict[int, float] = {}

    @property
    def dirty(self) -> bool:
        return self.summary.model != self.saves.current.state

    async def periodic(self) -> None:
        """到期后按完整步保存。采棋时模型不变，可在引擎推进批之间执行。"""
        if self.budget.saving_in(self.dirty) == 0:
            await self.saves.save(self.summary.model)
            self.writer.flush()
            self.budget.saved()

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
        model = self.summary.model
        try:
            check_space(self.saves.root, self.saves.config, self.saves.current, archive=True)
        except (OSError, RuntimeError) as exc:
            warn(f"为完整检查点保留空间，跳过第 {model.model_step} 步归档：{exc}")
            self.log.write("archive_error", {"message": str(exc), "model_step": model.model_step})
            return
        reply = await self.engine.request("export_weights")
        if reply["ok"]:
            if not reply["result"]["weights_only"] or any(reply["result"][k] != v for k, v in asdict(model).items()):
                raise RuntimeError("导出权重版本不符")
            self.log.write("archive", reply["result"])
        else:
            warn(f"历史权重导出失败：{reply['error']}")
            self.log.write("archive_error", reply["error"])

    async def train(self, update: NextUpdate, game_id: int, *, advance: bool) -> list[Message] | None:
        """执行一个有序取样计划。成功返回空列表，缺池返回逐池缺口，开始前被中断返回 None。

        game_id 为本步可见水位，advance 指定是否计入计划。只在收到完整、匹配的回执后推进计数。
        """
        batches = update.train.batches
        model = self.summary.model
        progress = {"game_id": game_id, "plan_steps": model.plan_steps + int(advance)}
        events = []
        reply = await self._business(
            "train", events.append, batches=batches, steps=1, progress=progress
        )
        if self._interrupted(reply) and reply["result"]["completed_steps"] == 0 and not events:
            return None
        state = result(reply)
        if (state["completed_steps"] == 0 and state["model_step"] == model.model_step
                and not events and state.get("deficits")):
            return state["deficits"]
        step = model.model_step + 1
        if (
            state["completed_steps"] != 1
            or state["model_step"] != step
            or len(events) != 1
            or events[0].get("event") != "train_metrics"
            or events[0]["model_step"] != step
            or len(events[0]["batches"]) != len(batches)
            or any(actual.get(k) != v for spec, actual in zip(batches, events[0]["batches"])
                   for k, v in spec.items())
        ):
            raise RuntimeError(f"训练更新回执不一致：{reply}")
        version = events[0]["model_version"]
        if not version or version == model.model_version:
            raise RuntimeError("完整更新未产生新权重版本")
        self.summary.model = ModelState(step, version, **progress)
        totals = self.summary.windows_by_size
        for batch in events[0]["batches"]:
            size = batch["board_size"]
            totals[size] = totals.get(size, 0) + batch["batch_size"]
        self.budget.completed += 1
        self.log.write("plan_update", {**asdict(update.key), **progress, "advance": advance,
                                       "model_step": step, "model_version": version, "batches": batches})
        try:
            self.writer.record(events[0])
        except Exception as exc:
            warn(f"TensorBoard 指标交付失败：{exc}")
        interval = self.saves.config.archive_interval_steps
        if interval and step % interval == 0:
            await self.export()
        return []

    def _interrupted(self, reply: Message) -> bool:
        return self.budget.stop.is_set() and reply.get("error", {}).get("code") == "interrupted"

    def _collection_health(self, turn: Round, stats: Message, delivery: GameDelivery) -> None:
        """逐请求统计缓存和吞吐。仅比较满并发的完整批次，避免把补采尾盘当成性能下降。"""
        options = self.by_size[str(turn.board_size)]
        cache = stats["encoder_cache"]
        if not delivery.committed:
            return
        hits = cache["hits"] / max(1, cache["requests"])
        rate = sum(g["move_count"] for g in delivery.committed) / max(delivery.seconds, 1e-6)
        full = len(delivery.committed) == turn.target >= options["parallel_games"]
        problems = []
        unavailable = cache_warning(cache)
        if reason := stats["graph"]["fallback_reason"]:
            detail = {"not_cuda": "当前设备是 CPU", "no_root_projection": "没有可复用的根投影",
                      "no_real_prefix": "段长为 1", "insufficient_graph_memory": "录图显存不足"}
            problems.append(f"CUDA Graph 已回退到普通前向（{detail.get(reason, reason)}）")
        if cache["rows_per_slot"] and full and cache["requests"] >= 10000 and hits < .5:
            problems.append("Encoder 命中率低于 50%")
        if full and rate < .5 * self._previous_rate.get(turn.board_size, 0):
            problems.append("每秒实走手数低于上个完整批次的一半")
        if full:
            self._previous_rate[turn.board_size] = rate
        resigned = sum(g["end_reason"] == "resignation" for g in delivery.committed)
        self.log.write("collection_health", dict(round_id=turn.id, model_step=turn.step, board_size=turn.board_size,
                       encoder_bytes=cache["limit_bytes"], hit_rate=hits, moves_per_second=rate,
                       resigned=resigned, games=len(delivery.committed),
                       resign_rate=resigned / len(delivery.committed),
                       warnings=[unavailable, *problems] if unavailable else problems))
        if problems or self.saves.config.resign_policy == "auto_v1":
            warn(f"第 {turn.id} 批 {turn.board_size} 路 Step {turn.step}，Encoder 上限 {cache['limit_bytes']} B，命中 {hits:.1%}，"
                 f"{rate:.2f} 手/s，认输 {resigned}/{len(delivery.committed)} 盘。{'，'.join(problems)}")

    async def collect(self, store: GameStore, turn: Round) -> list[Message]:
        """按开局序号补齐本批。单工作者串行提交已交付完局，排空且核对后归还数据库。"""
        config = self.saves.config
        options = self.by_size[str(turn.board_size)]
        decision = store.resignation(turn, auto=config.resign_policy == "auto_v1")
        overrides = decision.request(turn.missing, turn.target) if decision else {}
        if decision:
            self.log.write("resign_decision", {"round_id": turn.id, "board_size": turn.board_size, **decision.fields()})
        serial = store.reserve(turn.id)
        if self.budget.finished():
            return []
        selected = [i for i, slot in enumerate(turn.missing) if slot in turn.selected]
        self.log.write(
            "collection_seed", {"collection_id": serial, "round_id": turn.id, "version": turn.version,
                                "board_size": turn.board_size, "batch": turn.batch, "target": turn.target,
                                "position": asdict(turn.key) if turn.key else None}
        )
        model = self.summary.model
        delivery = GameDelivery(store, model.model_step, self.log.write, turn, serial, options=options,
                                version=model.model_version, decision=decision)
        # 请求本身限制事件数。读取协程不等待磁盘或数据库，提交失败也要排空在途消息。
        queue: asyncio.Queue[Message | None] = asyncio.Queue(len(turn.missing) + 1)

        def receive(event: Message) -> None:
            # 在首盘完成之前也能定位降级原因。仅完局交给数据库，保持队列上限和中断排空语义。
            if event["event"] == "encoder_cache":
                if problem := cache_warning(event["encoder_cache"]):
                    self.log.write("encoder_cache_warning", dict(request_id=event["request_id"], round_id=turn.id,
                                   model_step=turn.step, board_size=turn.board_size, message=problem))
                    warn(f"【警告】第 {turn.id} 批 {turn.board_size} 路 Step {turn.step}，{problem}，"
                         "本批将直接推理，采棋和训练继续。")
                return
            queue.put_nowait(event)

        async def commit() -> None:
            while (event := await queue.get()) is not None:
                await asyncio.to_thread(delivery.receive, event)
                if delivery.errors:
                    self.budget.request_stop("棋谱提交失败")

        worker = asyncio.create_task(commit())
        try:
            reply = await self._business(
                "selfplay",
                receive,
                report_cache=True,
                games=len(turn.missing),
                board_size=turn.board_size,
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
            totals = self.summary.games_by_size
            totals[turn.board_size] = totals.get(turn.board_size, 0) + len(delivery.committed)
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
                budget_mode=options["budget_mode"],
            )
        except Exception as exc:
            warn(f"复盘交付失败：{exc}")
        return delivery.committed
