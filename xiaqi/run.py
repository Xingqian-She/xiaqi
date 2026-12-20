"""实验生命周期、单机调度和统一收尾。"""

import asyncio
import json
import os
import signal
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .checkpoints import Saves, Snapshot, latest, load
from .database import GameStore, open_database
from .dispatch import locate, run_schedule
from .engine_client import DEFAULT_ENGINE, EngineClient, open_engine, result
from .events import EventLog, warn
from .experiment import (
    DEFAULT_CONFIG,
    RunConfig,
    locked_experiment,
    parse_config,
    read_config,
)
from .metrics import TrainingWriter
from .plan import Train
from .schedule import Budget, Limits, RunSummary
from .tasks import Tasks
from .viewer.archive import RoundPublisher, display_count


async def validate_engine(config: RunConfig) -> None:
    """调用真实引擎解析配置，无模型分配、建库和文件写入。"""
    binary = os.environ.get("XIAQI_ENGINE", str(DEFAULT_ENGINE))
    stages = [stage.batches for stage in config.plan.stages if isinstance(stage, Train)]
    proc = await asyncio.create_subprocess_exec(
        binary, "--check", json.dumps(config.engine_settings, allow_nan=False),
        json.dumps(stages, allow_nan=False), start_new_session=True
    )
    if await proc.wait():
        raise ValueError("引擎配置无效，请检查上方字段诊断")


async def _run_engine(
    engine: EngineClient,
    root: Path,
    store: GameStore,
    config: RunConfig,
    selected: Snapshot | None,
    budget: Budget,
    log: EventLog,
    show: int,
    summary: RunSummary,
    init_only: bool,
) -> None:
    collect = budget.limits.mode == "collect"
    saves = Saves(root, config, engine, selected, budget.limits.duration is not None)
    if selected:
        ahead = store.validate_progress(selected.game_id, selected.model_step)
        if ahead:
            warn(f"保留并回填 {ahead} 盘来源步数高于恢复点的棋谱")
        await load(engine, root, config, selected, collect=collect)
        if collect:
            state = result(await engine.request("status"))
            if state["optimizer_location"] != "weights_only" or state["pool_allocated"]:
                raise RuntimeError("纯采棋意外分配了训练资源")
        summary.recovery = f"Step {selected.model_step} {selected.path}"
        log.write("loaded", {**asdict(selected), "mode": "weights" if collect else "resume"})
    else:
        initial = await saves.save()
        log.write("initial", initial)
    summary.pending = locate(store, config, saves.current.model_version, summary.step, summary.plan_steps).description
    writer = TrainingWriter(root, selected.model_step if selected else None)
    publisher = RoundPublisher(root, log.run_id)
    tasks = Tasks(saves, budget, summary, log, writer, publisher)
    failure = None
    try:
        if not selected:
            await tasks.export()
            if collect:
                await load(engine, root, config, saves.current, collect=True)
        if init_only:
            budget.request_stop("仅初始化")
        elif not budget.finished():
            await run_schedule(tasks, store, show)
    except Exception as exc:
        failure = exc
        raise
    finally:
        try:
            if not saves.failed and not saves.closed:
                final = await tasks.save(quit=True)
                if final["model_step"] != summary.step or saves.current.model_step != summary.step:
                    raise RuntimeError(f"结束步数与实际状态不一致：{final}")
                writer.flush()
        except Exception as error:
            log.write("shutdown_error", {"message": str(error)})
            if failure:
                raise RuntimeError(f"业务失败：{failure}；收尾失败：{error}") from error
            raise
        finally:
            summary.recovery = f"Step {saves.current.model_step} {saves.current.path}"
            await publisher.drain()
            await asyncio.to_thread(writer.close)
            summary.observations = f"TensorBoard {writer.status}，复盘 {publisher.status}"


async def run_experiment(
    name: str,
    *,
    new: bool,
    runs: Path | None = None,
    config_file: Path | None = None,
    steps: int | None = None,
    mode: str | None = None,
    games: int | None = None,
    board_size: int | None = None,
    show_games: int | None = None,
    duration: float | None = None,
    init_only: bool = False,
) -> RunSummary:
    """在 Linux 前台独占实验。duration 为秒，从进入函数计时，达到数量或时限即安全结束。

    只采按本次提交数，仅此模式可用 board_size 选已声明尺寸。其余按新增完整更新数。Ctrl+C 在同一安全边界结束。核心故障抛异常，
    收尾尽力保全可信状态。正常返回本次实际进度，实验锁及数据库均已释放。
    """
    started = monotonic()
    if init_only and (not new or any(v is not None for v in (duration, steps, games, board_size, show_games, mode))):
        raise ValueError("--init-only 仅用于新建，不能同时指定运行任务")
    with locked_experiment(name, new=new, runs=runs) as experiment:
        root = experiment.root
        if new and any(p.name != ".writer.lock" for p in root.iterdir()):
            raise ValueError(f"实验目录非空，请使用 resume 或新名字：{root}")
        if new:
            original = (config_file or DEFAULT_CONFIG).read_bytes()
            config = parse_config(original, "0" * 32)
        else:
            config = read_config(root, new=False, source=config_file)
        selected = None if new else latest(root, config)
        limits = Limits.resolve(config, mode, steps, games, duration, board_size)
        if limits.mode == "train" and show_games is not None:
            raise ValueError("--show-games 仅用于采棋")
        show = display_count(show_games, config.games_per_task) if limits.mode != "train" else 0
        budget = Budget(limits, config.checkpoint_interval_seconds, started)
        loop = asyncio.get_running_loop()
        prior = signal.getsignal(signal.SIGINT)
        prior_term = signal.getsignal(signal.SIGTERM)
        loop.add_signal_handler(signal.SIGINT, budget.request_stop, "前台 Ctrl+C")
        loop.add_signal_handler(signal.SIGTERM, budget.request_stop, "收到 SIGTERM")
        timer = None
        if duration is not None:
            timer = loop.call_later(max(0, budget.deadline - monotonic()), budget.request_stop, "达到运行时长")
        summary = RunSummary()
        if selected:
            summary.step = summary.initial = selected.model_step
            summary.plan_steps = selected.plan_steps
            summary.recovery = f"待核验 Step {selected.model_step} {selected.path}"
        reason = "核心业务失败"
        try:
            if new:
                await validate_engine(config)
                config = read_config(root, new=True, source=original)
            with EventLog(root / "events.jsonl") as log:
                log.write(
                    "start",
                    {
                        "operation": limits.mode,
                        "show_games": show,
                        "limits": asdict(limits),
                        "config": asdict(config),
                        "new": new,
                    },
                )
                try:
                    with open_database(experiment, create=new) as store:
                        if new or not budget.finished():
                            async with open_engine(
                                root, config.engine_settings, log.trace, writer_fd=experiment.writer_fd
                            ) as engine:
                                await _run_engine(
                                    engine, root, store, config, selected, budget, log, show, summary, init_only
                                )
                    reason = budget.reason
                    log.write("finish", {**asdict(summary), "reason": reason, "seconds": monotonic() - started})
                except Exception as exc:
                    # 已确认的业务回执可能领先于已发布快照，失败时不能把内存位置当作恢复点。
                    summary.pending = f"本次异常退出，使用 doctor {name} --verify 核对已发布进度"
                    log.write("failure", {**asdict(summary), "message": str(exc)})
                    raise
            summary.observations += f"，普通日志丢失 {log.dropped} 条，数据库正常关闭"
            return summary
        finally:
            if timer:
                timer.cancel()
            loop.remove_signal_handler(signal.SIGINT)
            signal.signal(signal.SIGINT, prior)
            loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, prior_term)
            print(summary.report(reason, monotonic() - started), flush=True)
