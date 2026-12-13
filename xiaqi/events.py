"""辅助观察的失败边界。队列只持有不再修改的事件，不能据此推导恢复状态。"""

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from time import sleep
from typing import Any


def warn(message: str) -> None:
    """诊断通道自身不可写时也不得影响引擎。"""
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        pass


class EventLog:
    """每次运行独立 run_id。单写入线程有界异步追加，磁盘失败或积压只影响日志。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.run_id = uuid.uuid4().hex
        self.dropped = 0
        self.disabled = False
        self._queue: Queue[dict[str, Any] | None] = Queue(512)
        self._thread = Thread(target=self._consume, daemon=True, name="events")
        try:
            self._thread.start()
        except Exception as exc:
            self.disabled = True
            warn(f"事件日志无法启动：{exc}")

    def write(self, kind: str, data: dict[str, Any]) -> None:
        """同步登记时间后交给后台线程。调用后不得修改嵌套数据。"""
        if not self.disabled:
            try:
                self._queue.put_nowait(
                    {
                        **data,
                        "kind": kind,
                        "run_id": self.run_id,
                        "time": datetime.now(timezone.utc).isoformat(),
                    }
                )
                return
            except Full:
                if not self.dropped:
                    warn("事件日志队列已满，跳过积压事件")
        self.dropped += 1

    def trace(self, direction: str, message: dict[str, Any]) -> None:
        """保留可关联 ID 和指标，棋谱正文及逐手诊断由专属模块保存。"""
        if direction == "receive" and message.get("event") == "game_finished":
            message = {k: v for k, v in message.items() if k not in ("review", "encoder_trace", "game")}
        if direction == "send" and message.get("command") == "add_games":
            message = {
                "request_id": message["request_id"],
                "command": "add_games",
                "game_ids": [g["game_id"] for g in message["games"]],
            }
        self.write(direction, message)

    def _consume(self) -> None:
        stream = None
        try:
            while (item := self._queue.get()) is not None:
                line = (json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n").encode()
                for attempt in range(3):
                    try:
                        if stream is None:
                            stream = self.path.open("ab+", buffering=0)
                            if stream.tell():
                                stream.seek(-1, 2)
                                if stream.read(1) != b"\n":
                                    stream.write(b"\n")
                        if stream.write(line) != len(line):
                            raise OSError("事件日志短写")
                        stream.flush()
                        break
                    except OSError:
                        if stream:
                            stream.close()
                            stream = None
                        if attempt == 2:
                            raise
                        sleep(0.1)
        except Exception as exc:
            self.disabled = True
            self.dropped += self._queue.qsize() + 1
            warn(f"事件日志已停用，采棋和训练继续：{exc}")
        finally:
            if stream:
                try:
                    stream.close()
                except Exception as exc:
                    warn(f"事件日志关闭失败：{exc}")

    def close(self) -> None:
        """有界等待。后台故障、积压和超时报告警告。"""
        if self._thread.is_alive():
            try:
                self._queue.put(None, timeout=1)
            except Full:
                warn("事件日志排空超时")
                return
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                warn("事件日志关闭超时")
        if self.dropped:
            warn(f"本次缺少约 {self.dropped} 条普通日志")

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
