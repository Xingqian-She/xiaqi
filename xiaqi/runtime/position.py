"""纯计划与已提交批次之间的只读定位。生产查询和内存示例使用同一判断。"""

from collections.abc import Callable
from dataclasses import dataclass

from ..database.records import Round
from ..experiment.checkpoints import ModelState
from ..experiment.config import RunConfig
from ..plan import NextUpdate, StageKey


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


def locate(find_round: Callable[[str, StageKey], Round | None], config: RunConfig, model: ModelState) -> Position:
    """从完整步及同版已提交开局确定接续点。不分配任务，不改数据库。批次与计划不符时抛错。

    find_round 按权重版本和阶段键查询最后一批，正式运行在锁内串行调用。每个位置只允许最后一批未完成，故前面的批次都按整批计数。
    缺口补采也要先完成已分配的开局，即使回填后已经可以抽样。
    """
    update = config.plan.next_update(model.plan_steps)

    def last(key: StageKey, sizes: set[int]) -> Round | None:
        turn = find_round(model.model_version, key)
        if turn and (turn.version != model.model_version or turn.key != key or turn.step != model.model_step
                     or turn.board_size not in sizes or turn.target != config.games_per_task):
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
