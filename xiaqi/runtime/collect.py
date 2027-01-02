"""一个采棋请求从分配后到提交排空的全部操作。交付校验见 delivery。"""

import asyncio
from dataclasses import asdict
from pathlib import Path

from ..database.records import Round
from ..database.store import GameStore
from ..engine.client import Message, result
from ..events import warn
from ..viewer.archive import RoundPublisher
from .control import RunControl
from .delivery import GameDelivery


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


class Collector:
    """本次运行的生效采棋设置、复盘交付和按尺寸记录的完整批次速率。"""

    def __init__(self, by_size: dict[str, Message], publisher: RoundPublisher) -> None:
        self.by_size = by_size
        self.publisher = publisher
        self._previous_rate: dict[int, float] = {}

    def _collection_health(self, run: RunControl, turn: Round, stats: Message, delivery: GameDelivery) -> None:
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
        run.log.write("collection_health", dict(round_id=turn.id, model_step=turn.step, board_size=turn.board_size,
                       encoder_bytes=cache["limit_bytes"], hit_rate=hits, moves_per_second=rate,
                       resigned=resigned, games=len(delivery.committed),
                       resign_rate=resigned / len(delivery.committed),
                       warnings=[unavailable, *problems] if unavailable else problems))
        if problems or run.config.resign_policy == "auto_v1":
            warn(f"第 {turn.id} 批 {turn.board_size} 路 Step {turn.step}，Encoder 上限 {cache['limit_bytes']} B，命中 {hits:.1%}，"
                 f"{rate:.2f} 手/s，认输 {resigned}/{len(delivery.committed)} 盘。{'，'.join(problems)}")

    async def collect(self, run: RunControl, store: GameStore, turn: Round) -> list[Message]:
        """按开局序号补齐本批。单工作者串行提交已交付完局，排空且核对后归还数据库。"""
        config = run.config
        options = self.by_size[str(turn.board_size)]
        decision = store.resignation(turn, auto=config.resign_policy == "auto_v1")
        overrides = decision.request(turn.missing, turn.target) if decision else {}
        if decision:
            run.log.write("resign_decision", {"round_id": turn.id, "board_size": turn.board_size, **decision.fields()})
        serial = store.reserve(turn.id)
        if run.budget.finished():
            return []
        selected = [i for i, slot in enumerate(turn.missing) if slot in turn.selected]
        run.log.write(
            "collection_seed", {"collection_id": serial, "round_id": turn.id, "version": turn.version,
                                "board_size": turn.board_size, "batch": turn.batch, "target": turn.target,
                                "position": asdict(turn.key) if turn.key else None}
        )
        model = run.summary.model
        delivery = GameDelivery(store, model.model_step, run.log.write, turn, serial, options=options,
                                version=model.model_version, decision=decision)
        # 请求本身限制事件数。读取协程不等待磁盘或数据库，提交失败也要排空在途消息。
        queue: asyncio.Queue[Message | None] = asyncio.Queue(len(turn.missing) + 1)

        def receive(event: Message) -> None:
            # 在首盘完成之前也能定位降级原因。仅完局交给数据库，保持队列上限和中断排空语义。
            if event["event"] == "encoder_cache":
                if problem := cache_warning(event["encoder_cache"]):
                    run.log.write("encoder_cache_warning", dict(request_id=event["request_id"], round_id=turn.id,
                                   model_step=turn.step, board_size=turn.board_size, message=problem))
                    warn(f"【警告】第 {turn.id} 批 {turn.board_size} 路 Step {turn.step}，{problem}，"
                         "本批将直接推理，采棋和训练继续。")
                return
            queue.put_nowait(event)

        async def commit() -> None:
            while (event := await queue.get()) is not None:
                await asyncio.to_thread(delivery.receive, event)
                if delivery.errors:
                    run.budget.request_stop("棋谱提交失败")

        worker = asyncio.create_task(commit())
        try:
            reply = await run.execute(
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
            run.summary.committed += len(delivery.committed)
            totals = run.summary.games_by_size
            totals[turn.board_size] = totals.get(turn.board_size, 0) + len(delivery.committed)
            run.summary.finished_games += delivery.received
            run.summary.started_games += delivery.received  # 无最终回执时只能确认已完局的盘数。
        stats = reply.get("result", {})
        started = stats.get("started_games", delivery.received)
        if not delivery.received <= started <= len(turn.missing):
            raise RuntimeError("引擎开局数与完局数不符")
        run.summary.started_games += started - delivery.received
        if not run.interrupted(reply):
            result(reply)
        delivery.finish(reply)
        if not run.interrupted(reply) and delivery.received != len(turn.missing):
            raise RuntimeError("完整采棋请求数量不符")
        if decision and delivery.committed:
            store.record_trials(turn, decision, stats["resignation"], delivery.committed)
        self._collection_health(run, turn, stats, delivery)
        if run.budget.limits.mode == "collect":
            run.budget.completed += len(delivery.committed)
        try:
            file = None if run.dirty else Path(run.saves.current.path)
            await self.publisher.submit(
                turn.id,
                turn.step,
                stats,
                turn.selected,
                delivery.reviews,
                file,
                target=turn.target,
                mixed=run.budget.limits.mode == "mixed",
                budget_mode=options["budget_mode"],
            )
        except Exception as exc:
            warn(f"复盘交付失败：{exc}")
        return delivery.committed
