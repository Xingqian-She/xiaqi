"""按全局保存步组织一次有限的只训练任务。"""

import asyncio
import json
import signal
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from .database import GameStore, open_database
from .engine_client import EngineClient, Message, open_engine
from .experiment import RunConfig, locked_experiment, read_config, select_checkpoint


class EventLog:
    """每次启动分配 run_id，完整追加指标和回执；发送回填页时只记 ID。"""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.run_id = uuid.uuid4().hex

    def write(self, kind: str, data: Message) -> None:
        record = {**data, "kind": kind, "run_id": self.run_id, "time": datetime.now(timezone.utc).isoformat()}
        self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def trace(self, direction: str, message: Message) -> None:
        if direction == "send" and message.get("command") == "add_games":
            message = {"request_id": message["request_id"], "command": "add_games",
                       "game_ids": [g["game_id"] for g in message["games"]]}
        self.write(direction, message)


def _result(reply: Message) -> Message:
    if not reply["ok"]:
        raise RuntimeError(f'{reply["request_id"]} {reply["error"]["code"]}：{reply["error"]["message"]}')
    return reply["result"]


async def _save(engine: EngineClient, command: str, loaded: Path | None) -> Message:
    while True:
        reply = await engine.request(command)
        if reply["ok"]:
            result = reply["result"]
            print(f'{command} 完成，全局步 {result["model_step"]}，检查点 {result.get("path", "无")}', flush=True)
            return result
        error = reply["error"]
        if error["code"] != "save_failed":
            return _result(reply)
        previous = error.get("last_checkpoint")
        recovery = previous["path"] if previous else loaded
        message = f'{command} 保存失败：{error["message"]}。最近恢复点：{recovery or "尚无"}'
        if not sys.stdin.isatty():
            raise RuntimeError(message)
        print(message + "。修复后按回车重试。", file=sys.stderr, flush=True)
        if not await asyncio.to_thread(sys.stdin.readline):
            raise RuntimeError(message)


async def refill_from_database(engine: EngineClient, store: GameStore, config: RunConfig,
                               stop: asyncio.Event | None = None) -> None:
    """启动或释放池后，按最新已提交棋谱回填至容量目标或读完。每页核对实际留存及逐盘 ID。

    遇拒绝项或回执不完整抛 RuntimeError，保留库中记录和已经接收的棋谱。stop 可在页间结束回填。
    """
    target = config.engine_settings["pool"]["target_windows"]
    for page in store.pages(config.page_size):
        if stop is not None and stop.is_set():
            return
        result = _result(await engine.request("add_games", games=page))
        ids = result["accepted"] + result["duplicates"] + [r["game_id"] for r in result["rejected"]]
        if Counter(ids) != Counter(row["game_id"] for row in page):
            raise RuntimeError(f"导入回执与本页 ID 不符：{result}")
        if result["rejected"]:
            raise RuntimeError(f'棋谱复盘被拒绝：{result["rejected"]}')
        if result["status"]["window_count"] >= target:
            return


async def _train(engine: EngineClient, config: RunConfig, count: int, step: int, loaded: Path | None,
                 stop: asyncio.Event) -> None:
    stopping = asyncio.create_task(stop.wait())
    try:
        while count and not stop.is_set():
            requested = min(count, config.save_interval - step % config.save_interval)
            training = asyncio.create_task(engine.request("train", steps=requested))
            await asyncio.wait((training, stopping), return_when=asyncio.FIRST_COMPLETED)
            if stop.is_set():
                # 两个独立请求共享同一个持续读管道的 reader。
                reply, _ = await asyncio.gather(training, _save(engine, "save_and_quit", loaded))
                if not reply["ok"] and reply["error"]["code"] != "interrupted":
                    _result(reply)
                return
            result = _result(await training)
            if result["completed_steps"] == 0:
                pool = result["pool"]
                required = max(config.engine_settings["pool"]["min_train_windows"],
                               config.engine_settings["training"]["batch_size"])
                print(f'当前池 {pool}，开训还缺 {required - pool["window_count"]} 个起点', flush=True)
                break
            if result["completed_steps"] != requested or result["model_step"] != step + requested:
                raise RuntimeError(f"训练步数与回执不符：{result}")
            count -= requested
            step = result["model_step"]
            if step % config.save_interval == 0:
                await _save(engine, "save", loaded)
        await _save(engine, "save_and_quit", loaded)
    finally:
        stopping.cancel()
        await asyncio.gather(stopping, return_exceptions=True)


async def run_experiment(name: str, *, new: bool, runs: Path | None = None, config_file: Path | None = None,
                         checkpoint: Path | None = None, steps: int | None = None) -> None:
    """在 Linux 前台独占实验，按原配置训练本次指定的正数步。首次 SIGINT 请求完整保存退出。

    新建在业务前写第零步；续训校验文件内步数后回填。库或引擎失败时释放实验锁并抛异常。
    """
    if steps is not None and steps < 1:
        raise ValueError("--steps 须为正数")
    if new and checkpoint is not None:
        raise ValueError("显式检查点用于 resume")
    with locked_experiment(name, new=new, runs=runs) as experiment:
        root = experiment.root
        selected = select_checkpoint(root, new=new, explicit=checkpoint)
        config = read_config(root, new=new, source=config_file)
        total = steps if steps is not None else config.steps
        loaded = selected[0] if selected else None
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGINT)
        loop.add_signal_handler(signal.SIGINT, stop.set)
        try:
            with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
                log = EventLog(stream)
                log.write("start", {"root": str(root), "mode": "new" if new else "resume",
                                    "checkpoint": str(loaded) if loaded else None, "steps": total,
                                    "config": {**config.engine_settings, "run": {"steps": config.steps,
                                        "save_interval": config.save_interval, "page_size": config.page_size}}})
                try:
                    with open_database(experiment, create=new) as store:
                        async with open_engine(root, config.engine_settings, log.trace, writer_fd=experiment.writer_fd) as engine:
                            if selected:
                                reply = await engine.request("load_checkpoint", mode="resume", path=str(loaded))
                                if not reply["ok"]:
                                    raise RuntimeError(f'加载 {root / loaded} 失败：{reply["error"]["message"]}')
                                step = reply["result"]["model_step"]
                                if step != selected[1]:
                                    raise ValueError(f"文件 {root / loaded} 内步数为 {step}，文件名为 {selected[1]}")
                                log.write("loaded", {"path": str(loaded), **reply["result"]})
                                _result(await engine.request("status"))
                            else:
                                step = (await _save(engine, "save", None))["model_step"]
                            await refill_from_database(engine, store, config, stop)
                            await _train(engine, config, total, step, loaded, stop)
                except Exception as exc:
                    log.write("failure", {"message": str(exc)})
                    raise
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            signal.signal(signal.SIGINT, previous)
