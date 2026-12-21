"""调度策略按单调时间和已完成量决定下一项业务。单独测试时无需启动模型或数据库。"""

import asyncio
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from .checkpoints import ModelState
from .experiment import RunConfig


def duration_seconds(value: str) -> float:
    """正数加 s、m 或 h，允许小数，返回秒数。非法输入抛 ValueError。"""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smh])", value)
    if not match:
        raise ValueError("时长示例 45s、30m、8.5h")
    seconds = float(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("时长须为有限正数")
    return seconds


@dataclass(frozen=True)
class Limits:
    """本次目标。collect 按提交盘数，train/mixed 按新增完整步数，None 表示仅限时。"""

    mode: str
    count: int | None
    duration: float | None
    board_size: int | None = None

    @classmethod
    def resolve(
        cls, config: RunConfig, mode: str | None, steps: int | None, games: int | None, duration: float | None,
        board_size: int | None = None,
    ) -> "Limits":
        """显式时长屏蔽隐含数量，显式数量与时长先到者生效。仅 collect 可选池，参数冲突抛 ValueError。"""
        mode = mode or config.mode
        if mode not in ("collect", "train", "mixed"):
            raise ValueError("模式无效")
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("运行时长须为正数")
        if (mode == "collect" and steps is not None) or (mode != "collect" and games is not None):
            raise ValueError("只采棋用 --games，训练和混合用 --steps")
        if mode == "collect":
            board_size = config.board_size if board_size is None else board_size
            config.selfplay_for(board_size)
        elif board_size is not None:
            raise ValueError("--board-size 仅用于 --mode collect")
        count = games if mode == "collect" else steps
        if count is None and duration is None:
            count = config.games_per_task if mode == "collect" else config.steps
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError("本次数量须为正整数")
        return cls(mode, count, duration, board_size)


class Budget:
    """一个运行的时钟和停止原因。所有方法在同一事件循环调用，首次停止原因保持不变。"""

    def __init__(
        self, limits: Limits, interval: int, started: float, clock: Callable[[], float] = monotonic
    ) -> None:
        self.limits, self.clock, self.interval = limits, clock, interval
        self.started = started
        self.deadline = None if limits.duration is None else started + limits.duration
        self.due = started + interval
        self.stop = asyncio.Event()
        self.reason = ""
        self.completed = 0

    def request_stop(self, reason: str) -> None:
        """不取消在途请求，由调度器发出安全停止命令。"""
        if not self.stop.is_set():
            self.reason = reason
            self.stop.set()

    def finished(self) -> bool:
        """在同步准备操作后也检查当前时刻，避免定时回调尚未执行时发起新业务。"""
        if self.deadline is not None and self.clock() >= self.deadline:
            self.request_stop("达到运行时长")
        if self.limits.count is not None and self.completed >= self.limits.count:
            self.request_stop("完成目标数量")
        return self.stop.is_set()

    def saving_in(self, dirty: bool) -> float | None:
        """未更新无需定时器，过期后首次有更新时立即到期。"""
        return max(0.0, self.due - self.clock()) if dirty else None

    def saved(self) -> None:
        """仅成功发布新完整恢复点后重置周期。"""
        self.due = self.clock() + self.interval


@dataclass
class RunSummary:
    """独立于日志的本次计数。仅成功业务回执及真实提交可推进计数。"""

    initial: int = 0
    model: ModelState = ModelState(0, "", 0, 0)  # 引擎启动前还没有在线版本。
    started_games: int = 0
    finished_games: int = 0
    committed: int = 0
    games_by_size: dict[int, int] = field(default_factory=dict)
    windows_by_size: dict[int, int] = field(default_factory=dict)
    pending: str = "待核对计划位置"
    recovery: str = "尚无"
    observations: str = "观察通道未启动"

    def report(self, reason: str, seconds: float) -> str:
        """生成正常或故障退出的终端摘要。"""
        def counts(items: dict[int, int], unit: str) -> str:
            return "、".join(f"{n} 路 {count} {unit}" for n, count in sorted(items.items())) or f"0 {unit}"

        return (
            f"结束原因 {reason}，耗时 {seconds:.2f} 秒\n"
            f"已开局 {self.started_games}，完局 {self.finished_games}，已提交 {self.committed}，"
            f"舍弃未完局 {self.started_games - self.finished_games}\n"
            f"本次提交 {counts(self.games_by_size, '盘')}，抽取 {counts(self.windows_by_size, '个窗口')}\n"
            f"新增训练 {self.model.model_step - self.initial} 步，全局步 {self.initial} → {self.model.model_step}，"
            f"计划内累计 {self.model.plan_steps} 步\n混合计划接续位置　{self.pending}\n"
            f"最近恢复点 {self.recovery}，{self.observations}"
        )
