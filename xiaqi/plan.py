"""固定循环的结构与定位。这里只处理计划内完整步数，采集进度由棋谱库核对。"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Collect:
    """在同一权重上按整批采到至少 min_games 盘，超出的完局保留在本阶段。"""

    board_size: int
    min_games: int


@dataclass(frozen=True)
class Train:
    """执行 steps 次完整更新。batches 依次交给引擎的 train.batches，调用方只读。"""

    steps: int
    batches: tuple[dict[str, int], ...]


@dataclass(frozen=True)
class StageKey:
    """计划中的位置。循环和阶段从 1 开始，采集的 train_step 为 0，训练阶段内步号从 1 开始。"""

    cycle: int
    stage: int
    train_step: int = 0

    def label(self) -> str:
        """返回日志与恢复摘要共用的位置说明。"""
        return f"第 {self.cycle} 轮第 {self.stage} 阶段"


@dataclass(frozen=True)
class NextUpdate:
    """从上一个计划步之后到下一步为止。collects 可跨循环，每项仍须核对已提交的盘数。"""

    collects: tuple[tuple[StageKey, Collect], ...]
    key: StageKey
    train: Train


@dataclass(frozen=True)
class Plan:
    """经 parse_plan 解析的非空有序循环，至少包含一个训练阶段。"""

    stages: tuple[Collect | Train, ...]

    def next_update(self, plan_steps: int) -> NextUpdate:
        """给定已完成的计划内更新数，找出下一训练步及之前的连续采集。负数抛 ValueError。

        按已完成的最后一步定位，不展开重复步数。恰好完成一轮的训练时仍要经过轮末采集。
        """
        if type(plan_steps) is not int or plan_steps < 0:
            raise ValueError("plan_steps 必须是非负整数")
        per_cycle = sum(s.steps for s in self.stages if isinstance(s, Train))
        cycle, done = 0, 0
        if plan_steps:
            cycle, done = divmod(plan_steps - 1, per_cycle)
            done += 1  # 最后一个已完成步在该轮中的序号，从 1 开始。
        collects = []
        for index in range(2 * len(self.stages)):
            extra, at = divmod(index, len(self.stages))
            item = self.stages[at]
            if isinstance(item, Collect):
                if not done:
                    collects.append((StageKey(cycle + extra + 1, at + 1), item))
            elif done >= item.steps:
                done -= item.steps
            else:
                key = StageKey(cycle + extra + 1, at + 1, done + 1)
                return NextUpdate(tuple(collects), key, item)
        raise ValueError("计划中缺少训练阶段")


def parse_plan(raw: Any, sizes: set[int]) -> Plan:
    """检查 TOML [[plan]] 的顺序、字段、正数量与池引用，非法时指出阶段并抛 ValueError。

    批次明细沿用引擎 read_batches 与 training_deficits，在 new 安装配置前统一预检。
    """
    if not isinstance(raw, list) or not raw:
        raise ValueError("需要非空的 [[plan]]")
    stages: list[Collect | Train] = []
    for i, row in enumerate(raw, 1):
        where = f"plan 第 {i} 阶段"
        if not isinstance(row, dict):
            raise ValueError(f"{where} 必须是表")
        kind = row.get("kind")
        if kind == "collect" and set(row) == {"kind", "board_size", "min_games"}:
            size, count = row["board_size"], row["min_games"]
            if type(size) is not int or size not in sizes:
                raise ValueError(f"{where} 的 board_size 未声明或类型不正确")
            if type(count) is not int or count <= 0:
                raise ValueError(f"{where} 的 min_games 须为正整数")
            stages.append(Collect(size, count))
        elif kind == "train" and set(row) == {"kind", "steps", "batches"}:
            steps, batches = row["steps"], row["batches"]
            if type(steps) is not int or steps <= 0:
                raise ValueError(f"{where} 的 steps 须为正整数")
            if not isinstance(batches, list) or not batches or not all(isinstance(b, dict) for b in batches):
                raise ValueError(f"{where} 的 batches 须为非空的表数组")
            for batch in batches:
                if type(batch.get("board_size")) is not int or batch["board_size"] not in sizes:
                    raise ValueError(f"{where} 的 batches.board_size 未声明或类型不正确")
            stages.append(Train(steps, tuple(batches)))
        else:
            raise ValueError(f"{where} 的 kind 或字段无效：{row}")
    if not any(isinstance(stage, Train) for stage in stages):
        raise ValueError("循环计划至少需要一个训练阶段")
    return Plan(tuple(stages))
