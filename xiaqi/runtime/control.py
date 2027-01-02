"""引擎执行期间的安全停止、周期保存与本次运行摘要。"""

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..engine.client import EngineClient, Message, result
from ..events import EventLog, warn
from ..experiment.checkpoints import ModelState, Saves
from ..experiment.config import RunConfig
from ..metrics import TrainingWriter
from .budget import Budget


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


@dataclass
class RunControl:
    """单个运行借用的资源。业务请求串行，等待期间允许到期保存及一次安全停止。"""

    config: RunConfig
    engine: EngineClient
    saves: Saves
    budget: Budget
    summary: RunSummary
    log: EventLog
    writer: TrainingWriter

    @property
    def dirty(self) -> bool:
        return self.summary.model != self.saves.current.state

    async def periodic(self) -> None:
        """到期后按完整步保存。采棋时模型不变，可在引擎推进批之间执行。"""
        if self.budget.saving_in(self.dirty) == 0:
            await self.saves.save(self.summary.model)
            self.writer.flush()
            self.budget.saved()

    async def execute(self, command: str, receive: Callable[[Message], None], **args: Any) -> Message:
        """串行发送一次业务请求，中途仅允许控制命令。收回最终回执后再返回。"""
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
            self.saves.check_space(archive=True)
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

    def interrupted(self, reply: Message) -> bool:
        """只承认由本次安全停止引起的中断。其他引擎错误交给调用者处理。"""
        return (self.budget.stop.is_set() and reply.get("ok") is False
                and reply.get("error", {}).get("code") == "interrupted")
