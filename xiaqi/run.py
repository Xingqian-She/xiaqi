"""按完整推理批、逐盘事务和全局保存步组织有限的采集、训练或混合任务。"""

import asyncio
import json
import random
import signal
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from .database import GameStore, open_database
from .collection import GameDelivery
from .engine_client import EngineClient, Message, open_engine
from .experiment import RunConfig, locked_experiment, read_config, select_checkpoint
from .metrics import TrainingWriter
from .viewer.archive import RoundPublisher, display_count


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
        if direction == "receive" and message.get("event") == "game_finished" and "review" in message:
            message = {k: v for k, v in message.items() if k != "review"}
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


async def _import(engine: EngineClient, page: list[Message]) -> Message:
    result = _result(await engine.request("add_games", games=page))
    ids = result["accepted"] + result["duplicates"] + [r["game_id"] for r in result["rejected"]]
    if Counter(ids) != Counter(row["game_id"] for row in page):
        raise RuntimeError(f"导入回执与本页 ID 不符：{result}")
    if result["rejected"]:
        raise RuntimeError(f'棋谱复盘被拒绝：{result["rejected"]}')
    return result["status"]


async def refill_from_database(engine: EngineClient, store: GameStore, config: RunConfig,
                               stop: asyncio.Event | None = None) -> None:
    """启动或释放池后，按最新已提交棋谱回填至容量目标或读完。每页核对实际留存及逐盘 ID。

    遇拒绝项或回执不完整抛 RuntimeError，保留库中记录和已经接收的棋谱。stop 可在页间结束回填。
    """
    target = config.engine_settings["pool"]["target_windows"]
    for page in store.pages(config.page_size):
        if stop is not None and stop.is_set():
            return
        status = await _import(engine, page)
        if status["window_count"] >= target:
            return


async def _schedule(engine: EngineClient, store: GameStore, config: RunConfig, mode: str, count: int,
                    step: int, loaded: Path | None, stop: asyncio.Event, log: EventLog, root: Path,
                    show_games: int, current_file: Path | None) -> None:
    writer = TrainingWriter(root, step if loaded else None)
    publisher = RoundPublisher(root, log.run_id, config.engine_settings.get("selfplay", {}))
    sampler = random.Random(log.run_id)
    round_number = 0
    stopping = asyncio.create_task(stop.wait())
    quit_task = None
    business_error = None

    async def business(command: str, **args: Any) -> Message:
        nonlocal quit_task
        task = asyncio.create_task(engine.request(command, **args))
        await asyncio.wait((task, stopping), return_when=asyncio.FIRST_COMPLETED)
        if stop.is_set():
            quit_task = asyncio.create_task(_save(engine, "save_and_quit", loaded))
        return await task

    try:
        if mode != "collect":
            await refill_from_database(engine, store, config, stop)
        while count and not stop.is_set():
            if mode != "train":
                games = min(count, config.games_per_round) if mode == "collect" else config.games_per_round
                round_number += 1
                selected = []
                if show_games >= games:
                    print(f"尾轮仅 {games} 盘，展示数 {show_games} 须更小，本轮跳过展示。", flush=True)
                else:
                    selected = sorted(sampler.sample(range(games), show_games))
                delivery = GameDelivery(store, step, log.write)
                reply = await business("selfplay", games=games, on_event=delivery.receive,
                                       review_games=selected, trial_resign=True)
                delivery.finish(reply)
                if stop.is_set() and reply.get("error", {}).get("code") == "interrupted":
                    break
                if _result(reply)["completed_games"] != games:
                    raise RuntimeError(f"采集回执与请求不符：{reply}")
                await publisher.submit(round_number, step, reply["result"], selected, delivery.reviews, current_file)
                if mode == "collect":
                    count -= games
                    continue
                if stop.is_set():
                    break
                pool = await _import(engine, delivery.committed)
                if not pool["ready"] or pool["window_count"] < config.engine_settings["training"]["batch_size"]:
                    continue
            remaining = min(count, config.train_steps_per_round) if mode == "mixed" else count
            while remaining and not stop.is_set():
                requested = min(remaining, config.save_interval - step % config.save_interval)
                reply = await business("train", steps=requested, on_event=writer.record)
                if stop.is_set() and reply.get("error", {}).get("code") == "interrupted":
                    break
                result = _result(reply)
                if result["completed_steps"] == 0:
                    pool = result["pool"]
                    required = max(config.engine_settings["pool"]["min_train_windows"],
                                   config.engine_settings["training"]["batch_size"])
                    print(f'当前池 {pool}，开训还缺 {required - pool["window_count"]} 个起点', flush=True)
                    return
                if result["completed_steps"] != requested or result["model_step"] != step + requested:
                    raise RuntimeError(f"训练步数与回执不符：{result}")
                count -= requested
                remaining -= requested
                step = result["model_step"]
                current_file = None
                if step % config.save_interval == 0 and not stop.is_set():
                    current_file = Path((await _save(engine, "save", loaded))["path"])
                    writer.flush()
    except Exception as exc:
        business_error = exc
        raise
    finally:
        stopping.cancel()
        await asyncio.gather(stopping, return_exceptions=True)
        try:
            await (quit_task or _save(engine, "save_and_quit", loaded))
        except Exception as exc:
            log.write("shutdown_error", {"message": str(exc)})
            if business_error is not None:
                raise RuntimeError(f"业务失败：{business_error}\n引擎退出失败：{exc}") from exc
            raise
        finally:
            await publisher.drain()
            await asyncio.to_thread(writer.close)


async def run_experiment(name: str, *, new: bool, runs: Path | None = None, config_file: Path | None = None,
                         checkpoint: Path | None = None, steps: int | None = None,
                         mode: str | None = None, games: int | None = None, show_games: int | None = None) -> None:
    """在 Linux 前台独占实验。collect 按 games 完局数收尾，train/mixed 按 steps 新增更新数收尾。

    show_games 控制每轮抽样盘数，0 关闭，默认至多 8，必须小于完整轮局数。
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
        mode = config.mode if mode is None else mode
        if mode not in ("train", "collect", "mixed") or (mode == "collect" and steps is not None):
            raise ValueError("请选择有效模式，只采集使用 --games")
        if games is not None and (mode != "collect" or games < 1):
            raise ValueError("--games 仅用于只采集模式且须为正数")
        if mode == "train" and show_games is not None:
            raise ValueError("--show-games 仅用于 collect 或 mixed")
        show_games = display_count(show_games, config.games_per_round) if mode != "train" else 0
        total = steps if steps is not None else config.steps
        if mode == "collect":
            total = games or config.games_per_round
        loaded = selected[0] if selected else None
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGINT)
        loop.add_signal_handler(signal.SIGINT, stop.set)
        try:
            with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
                log = EventLog(stream)
                log.write("start", {"root": str(root), "mode": "new" if new else "resume",
                                    "checkpoint": str(loaded) if loaded else None, "operation": mode, "show_games": show_games,
                                    ("games" if mode == "collect" else "steps"): total,
                                    "config": {**config.engine_settings, "run": {"steps": config.steps,
                                        "mode": config.mode, "games_per_round": config.games_per_round,
                                        "train_steps_per_round": config.train_steps_per_round,
                                        "save_interval": config.save_interval, "page_size": config.page_size}}})
                try:
                    with open_database(experiment, create=new) as store:
                        settings = config.engine_settings
                        if mode != "train":
                            # 相同权重跨进程继续采棋时，从新随机流开局。空库保留配置种子。
                            last_id = store.latest_game_id()
                            seed = settings["engine"].get("selfplay_seed", settings["engine"]["seed"])
                            if last_id:
                                seed = (seed + last_id) % (1 << 63)
                            settings = {**settings, "engine": {**settings["engine"], "selfplay_seed": seed}}
                            log.write("collection_seed", {"selfplay_seed": seed, "latest_game_id": last_id})
                        async with open_engine(root, settings, log.trace, writer_fd=experiment.writer_fd) as engine:
                            if selected:
                                load_mode = "weights" if mode == "collect" else "resume"
                                reply = await engine.request("load_checkpoint", mode=load_mode, path=str(loaded))
                                if not reply["ok"]:
                                    raise RuntimeError(f'加载 {root / loaded} 失败：{reply["error"]["message"]}')
                                step = reply["result"]["model_step"]
                                if step != selected[1]:
                                    raise ValueError(f"文件 {root / loaded} 内步数为 {step}，文件名为 {selected[1]}")
                                log.write("loaded", {"path": str(loaded), **reply["result"]})
                                _result(await engine.request("status"))
                            else:
                                initial = await _save(engine, "save", None)
                                step = initial["model_step"]
                                if mode == "collect":
                                    _result(await engine.request("load_checkpoint", mode="weights", path=initial["path"]))
                            current_file = loaded if selected else Path(initial["path"])
                            await _schedule(engine, store, config, mode, total, step, loaded, stop, log,
                                            root, show_games, current_file)
                except Exception as exc:
                    log.write("failure", {"message": str(exc)})
                    raise
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            signal.signal(signal.SIGINT, previous)
