"""按引擎全局步数记录各头损失和分差诊断，不在子进程的 JSONL 读取回调中等待磁盘。"""

from pathlib import Path
from queue import Full, Queue
from threading import Thread
from time import time

from ..engine_client import Message
from ..events import warn


def _depth(index: int) -> str:
    return "d00_ROOT" if index == 0 else f"d{index:02d}"


def scalars(event: Message) -> dict[str, float]:
    """将一个完整 train_metrics 映射到标量。空标签只输出数量。"""
    values = {"loss/total": event["total_loss"], "optimizer/learning_rate": event["learning_rate"],
              "optimizer/gradient_norm": event["gradient_norm"], "optimizer/clipped": int(event["clipped"])}
    for name, head in event["heads"].items():
        n = head["full"]["count"]
        values[f"labels/{name}/full"] = n
        if n:
            values[f"loss/{name}/full"] = head["full"]["mean"]
        for i, item in enumerate(head["by_depth"]):
            key = f"{name}/{_depth(i)}"
            count = item["count"]
            values[f"labels/{key}"] = count
            if count:
                values[f"loss/{key}"] = item["mean"]
                values[f"contribution/{key}"] = head["weight"] * (count / n) * item["mean"]
    for key in ("score_mae_points", "score_rmse_points", "mean_gap_points", "stdev_gap_points",
                "predicted_stdev_points"):
        if key in event:
            values[f"score/{key.removeprefix('score_')}"] = event[key]
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        if key in event:
            values[f"cuda/{key}"] = event[key]
    return values


def _layout(event: Message) -> dict:
    return {group: {name: ["Multiline", [f"^{group}/{name}/{_depth(i)}$" for i in range(len(h["by_depth"]))]]
                    for name, h in event["heads"].items()}
            for group in ("loss", "labels", "contribution")}


class TrainingWriter:
    """调度线程单写。首次训练事件创建后台线程，退出时排空队列，出错只告警。"""

    def __init__(self, root: Path, resumed_step: int | None) -> None:
        """root 是实验目录。续训提供文件内完成步数 S，将旧事件中 S+1 起的数据标为过期。"""
        self.directory = root / "tensorboard"
        self.purge_step = None if resumed_step is None else resumed_step + 1
        self._queue: Queue[tuple[Message, float] | str] = Queue(maxsize=512)
        self._thread: Thread | None = None
        self._failed = False
        self._warned = False

    @property
    def status(self) -> str:
        """退出汇总，区分未启用、丢点和已关闭。"""
        if self._failed or self._warned or (self._thread and self._thread.is_alive()):
            return "降级"
        return "已关闭" if self._thread else "未启用"

    def record(self, event: Message) -> None:
        """提交只读训练事件，调用后不再修改该对象。队列满时舍弃曲线点，独立于普通日志。"""
        if self._failed or event.get("event") != "train_metrics":
            return
        if self._thread is None:
            self._thread = Thread(target=self._write, name="tensorboard", daemon=True)
            try:
                self._thread.start()
            except Exception as exc:
                self._failed = True
                self._thread = None
                warn(f"TensorBoard 无法启动：{exc}")
                return
        try:
            self._queue.put_nowait((event, time()))
        except Full:
            if not self._warned:
                warn("TensorBoard 写入积压，跳过曲线点")
                self._warned = True

    def _write(self) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(self.directory), purge_step=self.purge_step, max_queue=512, flush_secs=5) as out:
                layout = False
                while True:
                    item = self._queue.get()
                    if item == "close":
                        return
                    if item == "flush":
                        out.flush()
                        continue
                    event, walltime = item
                    if not layout:
                        out.add_custom_scalars(_layout(event))
                        layout = True
                    for tag, value in scalars(event).items():
                        out.add_scalar(tag, value, global_step=event["model_step"], walltime=walltime)
        except Exception as exc:
            self._failed = True
            warn(f"TensorBoard 写入失败：{exc}")

    def flush(self) -> None:
        """在检查点保存后请求按队列顺序刷新，写入器未启动时无操作。"""
        if self._thread and not self._failed:
            try:
                self._queue.put_nowait("flush")
            except Full:
                pass  # 后台仍每五秒定期刷新。
            except Exception as exc:
                self._failed = True
                warn(f"TensorBoard 刷新失败：{exc}")

    def close(self) -> None:
        """等待所有已接收的指标写完并关闭事件文件，之后不再调用 record。"""
        if self._thread:
            if self._thread.is_alive():
                try:
                    self._queue.put("close", timeout=2)
                except Full:
                    warn("TensorBoard 队列排空超时")
                    return
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                warn("TensorBoard 关闭超时，部分曲线未刷新")
