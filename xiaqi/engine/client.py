"""一个常驻 C++ 进程的并发 JSONL 请求与持续输出读取。"""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from ..events import warn

Message = dict[str, Any]
Trace = Callable[[str, Message], None]
DEFAULT_ENGINE = Path(__file__).resolve().parents[2] / "build/src/engine/xiaqi_engine"


def result(reply: Message) -> Message:
    """提取成功回执，业务失败保留请求 ID、错误码和具体原因。"""
    if not reply["ok"]:
        raise RuntimeError(f"{reply['request_id']} {reply['error']['code']}：{reply['error']['message']}")
    return reply["result"]


class EngineClient:
    """在同一个 asyncio 事件循环使用。每条请求等待自己的最终回执，事件同步交给 trace。"""

    def __init__(self, process: asyncio.subprocess.Process, trace: Trace) -> None:
        self._process = process
        self._trace = trace
        self._sequence = 0
        self._pending: dict[str, asyncio.Future] = {}
        self._events: dict[str, Callable[[Message], None]] = {}
        self._failure: Exception | None = None
        self._reader = asyncio.create_task(self._read_output())

    def _observe(self, direction: str, message: Message) -> None:
        try:
            self._trace(direction, message)
        except Exception as exc:
            warn(f"引擎观察回调已停用：{exc}")
            self._trace = lambda *_: None

    async def request(
        self, command: str, *, on_event: Callable[[Message], None] | None = None, **arguments: Any
    ) -> Message:
        """返回本请求的最终回执。在同一事件循环按序同步交付中间事件，断管或协议错误抛异常。"""
        if self._failure:
            raise self._failure
        self._sequence += 1
        key = f"r{self._sequence}"
        message = {**arguments, "request_id": key, "command": command}
        line = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
        self._observe("send", message)
        future = asyncio.get_running_loop().create_future()
        self._pending[key] = future
        if on_event:
            self._events[key] = on_event
        try:
            self._process.stdin.write(line)
            await self._process.stdin.drain()
            return await future
        finally:
            self._pending.pop(key, None)
            self._events.pop(key, None)
            if future.done() and not future.cancelled():
                future.exception()

    def _deliver(self, line: bytes) -> None:
        message = json.loads(line)
        future = self._pending.get(message["request_id"])
        if future is None or future.done():
            raise ValueError(f"意外的引擎请求 ID：{message}")
        self._observe("receive", message)
        if "event" in message:
            callback = self._events.get(message["request_id"])
            if callback:
                callback(message)
        else:
            if type(message.get("ok")) is not bool:
                raise ValueError(f"引擎回执缺少 ok：{message}")
            future.set_result(message)

    async def _read_output(self) -> None:
        pending = bytearray()
        try:
            while chunk := await self._process.stdout.read(65536):
                lines = chunk.split(b"\n")
                pending.extend(lines[0])
                if len(lines) > 1:
                    self._deliver(pending)
                    for line in lines[1:-1]:
                        self._deliver(line)
                    pending = bytearray(lines[-1])
            if pending:
                raise ValueError("引擎输出在一条 JSONL 消息中途断开")
            self._failure = ConnectionError("引擎输出已关闭，请检查 stderr 与启动配置")
        except Exception as exc:
            self._failure = exc
            # 协议已不可信。关闭输入使引擎在安全边界看见 EOF，排空管道解除输出背压。
            self._process.stdin.close()
            with suppress(Exception):
                while await self._process.stdout.read(65536):
                    pass
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(self._failure)

    async def close(self) -> int:
        """关闭 stdin，排空 stdout，等待子进程并返回退出码。正常调用方先等退出回执。"""
        self._process.stdin.close()
        with suppress(BrokenPipeError, ConnectionResetError):
            await self._process.stdin.wait_closed()
        await self._reader
        return await self._process.wait()


@asynccontextmanager
async def open_engine(
    root: Path, settings: Message, trace: Trace, *, writer_fd: int | None = None
) -> AsyncIterator[EngineClient]:
    """在独立会话启动引擎，继承 stderr 与可选的实验写锁。退出上下文时回收管道与进程。"""
    binary = os.environ.get("XIAQI_ENGINE", str(DEFAULT_ENGINE))
    process = await asyncio.create_subprocess_exec(
        binary,
        str(root),
        json.dumps(settings, allow_nan=False),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
        pass_fds=() if writer_fd is None else (writer_fd,),
        limit=4 << 20,  # 一盘可选的 Encoder 请求轨迹随完局事件交付。
    )
    client = EngineClient(process, trace)
    try:
        yield client
    except BaseException:
        await client.close()
        raise
    else:
        code = await client.close()
        if code:
            raise RuntimeError(f"引擎异常退出，退出码 {code}")
