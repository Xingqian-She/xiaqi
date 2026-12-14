"""实验生命周期、混合轮推进和统一收尾。"""

import asyncio
import json
import os
import random
import signal
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .checkpoints import Saves, Snapshot, check_space, latest, load
from .database import GameStore, Round, open_database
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
from .pool import import_page, refill_from_database
from .schedule import Budget, Limits, RunSummary
from .tasks import Tasks
from .viewer.archive import RoundPublisher, display_count


async def validate_engine(config: RunConfig) -> None:
    """调用真实引擎解析配置，无模型分配、建库和文件写入。"""
    binary = os.environ.get("XIAQI_ENGINE", str(DEFAULT_ENGINE))
    proc = await asyncio.create_subprocess_exec(
        binary, "--check", json.dumps(config.engine_settings, allow_nan=False), start_new_session=True
    )
    if await proc.wait():
        raise ValueError("引擎配置无效，请检查上方字段诊断")


def _round(store: GameStore, tasks: Tasks, show: int, sampler: random.Random, mixed: bool) -> Round:
    n = tasks.saves.config.games_per_round
    if not mixed and tasks.budget.limits.count is not None:
        n = min(n, tasks.budget.limits.count - tasks.budget.completed)
    if show >= n:
        warn(f"尾轮仅 {n} 盘，本轮跳过展示")
        show = 0
    return store.new_round(tasks.version, tasks.summary.step, n, sorted(sampler.sample(range(n), show)), mixed)


async def _schedule(tasks: Tasks, store: GameStore, show: int) -> None:
    config, budget, summary = tasks.saves.config, tasks.budget, tasks.summary
    mode = budget.limits.mode
    source = tasks.saves.current
    pending, remaining = source.round_id, source.remaining
    sampler = random.Random(tasks.log.run_id)
    required = config.required_windows
    pool = None
    if mode != "collect" and not budget.finished():
        pool = await refill_from_database(tasks.engine, store, config, budget.stop)
    water = store.latest_game_id()
    while not budget.finished():
        if mode != "collect":
            check_space(tasks.saves.root, config, tasks.saves.current)
        await tasks.periodic()
        if budget.finished():
            break
        if mode == "collect":
            await tasks.collect(store, _round(store, tasks, show, sampler, False))
            continue
        if not remaining:
            turn = store.find_round(tasks.version)
            if mode == "mixed":
                turn = turn or _round(store, tasks, show, sampler, True)
                if turn.missing:
                    committed = await tasks.collect(store, turn)
                    left = len(turn.missing) - len(committed)
                    summary.pending = f"本轮已采 {turn.target - left}/{turn.target} 盘"
                    if budget.finished():
                        break
                    if left:
                        raise RuntimeError(f"未完成本轮，仍缺 {left} 盘")
                    pool = await import_page(tasks.engine, committed)
                    water = store.latest_game_id()
                if pool["window_count"] < required:
                    store.skip(turn.id)
                    continue
                pending, remaining = turn.id, config.train_steps_per_round
            elif turn and not turn.missing:
                pending, remaining = turn.id, config.train_steps_per_round
            elif turn:
                warn("切换纯训练将改变权重，未完成采棋轮保留已有棋谱，下次混合重新开轮")
        if pool["window_count"] < required:
            raise RuntimeError(f"开训还缺 {required - pool['window_count']} 个起点")
        if budget.finished():
            break
        next_remaining = max(0, remaining - 1)
        progress = {"game_id": water, "round_id": pending if next_remaining else 0, "remaining": next_remaining}
        if await tasks.train(progress):
            remaining = next_remaining
            summary.pending = f"本轮剩余 {remaining} 步" if remaining else "无待完成更新"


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
        ahead = store.validate_progress(selected.game_id, selected.round_id, selected.model_step)
        if ahead:
            warn(f"保留并回填 {ahead} 盘来源步数高于恢复点的棋谱")
        await load(engine, root, config, selected, collect=collect)
        if collect:
            state = result(await engine.request("status"))
            if state["optimizer_location"] != "weights_only" or state["pool_allocated"]:
                raise RuntimeError("纯采棋意外分配了训练资源")
        summary.recovery = f"Step {selected.model_step} {selected.path}"
        if selected.remaining:
            summary.pending = f"混合轮剩余 {selected.remaining} 步"
        log.write("loaded", {**asdict(selected), "mode": "weights" if collect else "resume"})
    else:
        initial = await saves.save()
        log.write("initial", initial)
    writer = TrainingWriter(root, selected.model_step if selected else None)
    publisher = RoundPublisher(root, log.run_id, config.engine_settings["selfplay"])
    tasks = Tasks(saves, budget, summary, log, writer, publisher,
                  store.dumper() if config.archive_on_checkpoint else None)
    failure = None
    try:
        if not selected:
            await tasks.export()
            if collect:
                await load(engine, root, config, saves.current, collect=True)
        if init_only:
            budget.request_stop("仅初始化")
        elif not budget.finished():
            await _schedule(tasks, store, show)
        if config.archive_on_checkpoint:
            if tasks.dirty:
                await tasks.save()
            await tasks.export()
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
    await tasks.backup()


async def run_experiment(
    name: str,
    *,
    new: bool,
    runs: Path | None = None,
    config_file: Path | None = None,
    steps: int | None = None,
    mode: str | None = None,
    games: int | None = None,
    show_games: int | None = None,
    duration: float | None = None,
    init_only: bool = False,
) -> RunSummary:
    """在 Linux 前台独占实验。duration 为秒，从进入函数计时，达到数量或时限即安全结束。

    只采按本次提交数，其余按新增更新数。Ctrl+C 在同一安全边界结束。核心故障抛异常，
    收尾尽力保全可信状态。正常返回本次实际进度，实验锁及数据库均已释放。
    """
    started = monotonic()
    if init_only and (not new or any(v is not None for v in (duration, steps, games, show_games, mode))):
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
        limits = Limits.resolve(config, mode, steps, games, duration)
        if limits.mode == "train" and show_games is not None:
            raise ValueError("--show-games 仅用于采棋")
        show = display_count(show_games, config.games_per_round) if limits.mode != "train" else 0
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
