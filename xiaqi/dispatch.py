"""单机计划调度。按固定循环和完整更新定位，按数据库内同权重的批次接续采集。"""

import random
from dataclasses import dataclass

from .checkpoints import check_space
from .database import GameStore, Round
from .engine_client import Message
from .events import warn
from .experiment import RunConfig
from .plan import NextUpdate, StageKey
from .pool import import_page, refill_from_database
from .tasks import Tasks


@dataclass(frozen=True)
class Pending:
    """下一项采集。turn 非空时须先补齐已分配的批次，空时为该阶段新开一批。"""

    key: StageKey
    board_size: int
    turn: Round | None


@dataclass(frozen=True)
class Position:
    """当前混合计划的恢复位置。pending 为空才可把下一次成功的更新计入计划。"""

    update: NextUpdate
    pending: Pending | None
    description: str


def locate(store: GameStore, config: RunConfig, version: str, step: int, plan_steps: int) -> Position:
    """从完整步及同版已提交开局确定接续点。不分配任务，不改数据库。批次与计划不符时抛错。

    锁内串行调用。每个位置只允许最后一批未完成，故前面的批次都按整批计数。
    缺口补采也要先完成已分配的开局，即使回填后已经可以抽样。
    """
    update = config.plan.next_update(plan_steps)

    def last(key: StageKey, sizes: set[int]) -> Round | None:
        turn = store.find_round(version, key)
        if turn and (turn.step != step or turn.board_size not in sizes or turn.target != config.games_per_task):
            raise RuntimeError(f"{key.label()} 的采集批次 {turn.id} 与计划或权重不符")
        return turn

    for key, stage in update.collects:
        turn = last(key, {stage.board_size})
        done = turn.batch * turn.target - len(turn.missing) if turn else 0
        partial = turn if turn and turn.missing else None
        if partial or done < stage.min_games:
            text = f"{key.label()} {stage.board_size} 路已采 {done} 盘，最低 {stage.min_games} 盘"
            if partial:
                text += f"，第 {partial.batch} 批待补 {len(partial.missing)} 盘"
            return Position(update, Pending(key, stage.board_size, partial), text)

    key = update.key
    turn = last(key, {b["board_size"] for b in update.train.batches})
    text = f"{key.label()} 训练第 {key.train_step}/{update.train.steps} 步"
    if turn and turn.missing:
        text += f"前，{turn.board_size} 路补采批待补 {len(turn.missing)} 盘"
        return Position(update, Pending(key, turn.board_size, turn), text)
    return Position(update, None, text)


def _allocate(tasks: Tasks, store: GameStore, sampler: random.Random, show: int,
              size: int, key: StageKey | None = None) -> Round:
    """只采棋可按本次剩余盘数缩小尾批，计划采集及缺口补采都按完整批量分配。"""
    n = tasks.saves.config.games_per_task
    budget = tasks.budget
    if key is None and budget.limits.count is not None:
        n = min(n, budget.limits.count - budget.completed)
    if show >= n:
        warn(f"尾批仅 {n} 盘，本批跳过展示")
        show = 0
    return store.new_round(tasks.version, tasks.summary.step, n, sorted(sampler.sample(range(n), show)), size, key)


def _shortage(deficits: list[Message]) -> str:
    return "，".join(
        f"{d['board_size']} 路开训还缺 {d['missing_windows']} 个起点"
        f"（现有 {d['window_count']}，需要 {d['required_windows']}）" for d in deficits
    )


async def run_schedule(tasks: Tasks, store: GameStore, show: int) -> None:
    """在一次运行的预算内串行执行任务，停止前完成当前请求的交付和核验。

    独占借用实验和数据库，失败向调用方传播。日志和展示数据不参与进度判定。
    """
    config, budget, summary = tasks.saves.config, tasks.budget, tasks.summary
    mode = budget.limits.mode
    sampler = random.Random(tasks.log.run_id)
    if mode != "collect" and not budget.finished():
        await refill_from_database(tasks.engine, store, config, budget.stop)
    water = store.latest_game_id()
    zero_refill = None
    warned_extra = False
    while not budget.finished():
        if mode == "collect":
            await tasks.collect(store, _allocate(tasks, store, sampler, show, budget.limits.board_size))
            continue
        check_space(tasks.saves.root, config, tasks.saves.current)
        await tasks.periodic()
        position = locate(store, config, tasks.version, summary.step, summary.plan_steps)
        summary.pending = position.description
        if budget.finished():
            break
        pending = position.pending
        if not pending or mode == "train":
            if pending and not warned_extra:
                warn("计划尚有未完成的采集，纯训练更新权重后将重新采集这一组，原棋谱保留")
                warned_extra = True
            deficits = await tasks.train(position.update, water, advance=pending is None)
            if deficits is None:
                break
            if not deficits:
                zero_refill = None
                continue
            if mode == "train":
                raise RuntimeError(_shortage(deficits))
            if any(d["board_size"] == zero_refill for d in deficits):
                raise RuntimeError(f"补采整批未产生可抽起点，{_shortage(deficits)}")
            pending = Pending(position.update.key, deficits[0]["board_size"], None)
            if budget.finished():
                break

        turn = pending.turn or _allocate(tasks, store, sampler, show, pending.board_size, pending.key)
        committed = await tasks.collect(store, turn)
        if budget.finished():
            break
        if len(committed) != len(turn.missing):
            raise RuntimeError(f"采集批次 {turn.id} 交付数量不符")
        await import_page(tasks.engine, committed)
        water = store.latest_game_id()
        if pending.key.train_step and not turn.moves and not any(g["move_count"] for g in committed):
            zero_refill = turn.board_size
    summary.pending = locate(store, config, tasks.version, summary.step, summary.plan_steps).description
