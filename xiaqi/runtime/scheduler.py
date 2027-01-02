"""单机计划调度。按固定循环和完整更新定位，按数据库内同权重的批次接续采集。"""

import random

from ..database.records import Round
from ..database.store import GameStore
from ..engine.client import Message
from ..events import warn
from ..plan import StageKey
from .collect import Collector
from .control import RunControl
from .position import Pending, locate
from .refill import import_page, refill_from_database
from .train import NeedGames, Stopped, Updated, train_step


def _allocate(run: RunControl, store: GameStore, sampler: random.Random, show: int,
              size: int, key: StageKey | None = None) -> Round:
    """只采棋可按本次剩余盘数缩小尾批，计划采集及缺口补采都按完整批量分配。"""
    n = run.config.games_per_task
    budget = run.budget
    if key is None and budget.limits.count is not None:
        n = min(n, budget.limits.count - budget.completed)
    if show >= n:
        warn(f"尾批仅 {n} 盘，本批跳过展示")
        show = 0
    model = run.summary.model
    return store.new_round(model.model_version, model.model_step, n, sorted(sampler.sample(range(n), show)), size, key)


def _shortage(deficits: tuple[Message, ...]) -> str:
    return "，".join(
        f"{d['board_size']} 路开训还缺 {d['missing_windows']} 个起点"
        f"（现有 {d['window_count']}，需要 {d['required_windows']}）" for d in deficits
    )


async def run_schedule(run: RunControl, store: GameStore, collector: Collector, show: int) -> None:
    """在一次运行的预算内串行执行任务，停止前完成当前请求的交付和核验。

    独占借用实验和数据库，失败向调用方传播。日志和展示数据不参与进度判定。
    """
    config, budget, summary = run.config, run.budget, run.summary
    mode = budget.limits.mode
    sampler = random.Random(run.log.run_id)
    if mode != "collect" and not budget.finished():
        await refill_from_database(run.engine, store, config, budget.stop)
    imported_game_id = store.latest_game_id()
    empty_refill_size = None
    warned_extra = False
    while not budget.finished():
        if mode == "collect":
            await collector.collect(run, store, _allocate(run, store, sampler, show, budget.limits.board_size))
            continue
        run.saves.check_space()
        await run.periodic()
        position = locate(store.find_round, config, summary.model)
        summary.pending = position.description
        if budget.finished():
            break
        pending = position.pending
        if not pending or mode == "train":
            if pending and not warned_extra:
                warn("计划尚有未完成的采集，纯训练更新权重后将重新采集这一组，原棋谱保留")
                warned_extra = True
            outcome = await train_step(run, position.update, imported_game_id, advance=pending is None)
            match outcome:
                case Stopped():
                    break
                case Updated():
                    empty_refill_size = None
                    continue
                case NeedGames(deficits):
                    if mode == "train":
                        raise RuntimeError(_shortage(deficits))
                    if any(d["board_size"] == empty_refill_size for d in deficits):
                        raise RuntimeError(f"补采整批未产生可抽起点，{_shortage(deficits)}")
                    pending = Pending(position.update.key, deficits[0]["board_size"], None)
            if budget.finished():
                break

        turn = pending.turn or _allocate(run, store, sampler, show, pending.board_size, pending.key)
        committed = await collector.collect(run, store, turn)
        if budget.finished():
            break
        if len(committed) != len(turn.missing):
            raise RuntimeError(f"采集批次 {turn.id} 交付数量不符")
        await import_page(run.engine, committed)
        imported_game_id = store.latest_game_id()
        if pending.key.train_step and not turn.moves and not any(g["move_count"] for g in committed):
            empty_refill_size = turn.board_size
    summary.pending = locate(store.find_round, config, summary.model).description
