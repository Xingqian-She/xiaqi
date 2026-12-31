"""用指定配置测量完整采棋、训练、阶段切换与恢复。每个参数组合使用独立新实验。"""

import argparse
import asyncio
import json
from collections import OrderedDict
from pathlib import Path
from time import monotonic

import tomllib

from .checkpoints import Snapshot, latest, load, publish
from .collection import GameDelivery
from .database import open_database
from .engine_client import EngineClient, Message, open_engine
from .engine_client import result as _result
from .events import EventLog
from .experiment import DEFAULT_CONFIG, RunConfig, locked_experiment, parse_config, read_config, validate_engine
from .pool import refill_from_database
from .replay import replay


async def benchmark_config(root: Path, source: Path) -> tuple[RunConfig, Message]:
    """在新基准实验的写锁内预检所有尺寸，成功后才安装本次读取的 TOML 和实验身份。

    返回实验配置与默认尺寸的生效采棋参数。已有配置或引擎拒绝配置时抛 ValueError，不建库、不写配置。
    """
    if (root / "config.toml").exists():
        raise ValueError("请使用新基准实验名")
    original = source.read_bytes()
    settings = await validate_engine(parse_config(original, "0" * 32))
    cfg = read_config(root, new=True, source=original)
    return cfg, settings["by_size"][str(cfg.board_size)]


def shadow_misses(traces: list[list[int]], capacity: int, across: bool, lru: bool) -> int:
    """每盘单独重放输入 ID，返回总编码行数。-1 分手，每手第一项为受保护的真实根。

    capacity 是每盘可容纳的 H₀ 行数，零表示不缓存。across 控制跨手保留，lru 为假时按 FIFO 淘汰。
    """
    if capacity < 0:
        raise ValueError("缓存行数不能为负")
    misses = 0
    for trace in traces:
        cache = OrderedDict()
        root = None
        for key in trace:
            if key == -1:
                root = None
                if not across:
                    cache.clear()
                continue
            if root is None:
                root = key
            if key in cache:
                if lru:
                    cache.move_to_end(key)
                continue
            misses += 1
            if len(cache) == capacity:
                victim = next((k for k in cache if k != root), None)
                if victim is None:
                    continue
                del cache[victim]
            cache[key] = True
    return misses


def cache_report(traces: list[list[int]], slots: int, row_bytes: int) -> Message:
    """按并发槽均分字节，计算手内、盘内去重下界、单手最多不同输入数及各档模拟编码行数。"""
    if slots < 1 or row_bytes < 1:
        raise ValueError("并发槽数与单行字节数必须为正")
    per_hand = per_game = requests = max_hand = 0
    for trace in traces:
        hand = set()
        for k in trace:
            if k == -1:
                per_hand += len(hand)
                max_hand = max(max_hand, len(hand))
                hand.clear()
            else:
                hand.add(k)
                requests += 1
        per_hand += len(hand)
        max_hand = max(max_hand, len(hand))
        per_game += len(set(trace) - {-1})
    sweep = []
    for mb in (16, 32, 64, 128, 256, 512, 1024, 2048):
        capacity = (mb << 20) // slots // row_bytes
        for across in (False, True):
            for lru in (False, True):
                misses = shadow_misses(traces, capacity, across, lru)
                sweep.append(dict(mib=mb, rows_per_game=capacity, across=across, lru=lru, misses=misses))
    return dict(requests=requests, unique_per_hand=per_hand, unique_per_game=per_game, sweep=sweep,
                max_unique_per_hand=max_hand, root_only=shadow_misses(traces, 1, False, False))


async def probe_roots(engine: EngineClient, prefixes: list[list[int]]) -> Message:
    """各合法历史只搜索一个真实根，返回计数，不消耗正式采棋种子或交付棋谱。

    引擎须空闲，历史从空盘起算且未终局。引擎拒绝请求时抛 RuntimeError。
    """
    result = _result(await engine.request("search_probe", prefixes=prefixes))
    check_cache(result)
    backups = result["probe_backups"]
    if len(backups) != len(prefixes) or min(backups) < 1 or sum(backups) != result["root_backups"]:
        raise RuntimeError("固定局面逐根回传数与总数不符")
    return result


def check_cache(result: Message) -> None:
    """核对完整请求已执行的编码行、读出次数、动力学组数及固定池净字节。"""
    cache = result["encoder_cache"]
    if (result["forwards"]["encoder"]["samples"] != cache["requests"] - cache["hits"]
            or cache["peak_bytes"] > cache["limit_bytes"]):
        raise RuntimeError("Encoder 前向行数或缓存字节计数不符")
    fixed = cache["fixed"]
    branch = fixed["actual"] == "branch_a"
    if (sum(fixed[key] for key in ("self_kv_bytes", "z_bytes", "root_kv_bytes")) != result["cache_bytes"]
            or bool(fixed["fallback_reason"]) != (fixed["requested"] != fixed["actual"])):
        raise RuntimeError("推理缓存实际模式或字节计数不符")
    detail = result["inference"]
    boards = result["prepared_roots"] + sum(detail["new_leaves"].values())
    groups = sum((int(depth) + 1) * count for depth, count in detail["local_depths"].items())
    if (boards != result["forwards"]["prediction"]["samples"] or boards != sum(detail["local_depths"].values())
            or detail["dynamics_groups"] != (boards if branch else groups)):
        raise RuntimeError("预测棋盘或动力学有效组计数不符")


def measured_config(original: str, measurement: Message, *, budget_mode: str) -> str:
    """在原配置后附上实测数据。已有报告或测量与预检的生效预算模式不符时拒绝写入。"""
    doc = tomllib.loads(original)
    if "benchmark" in doc or measurement["budget_mode"] != budget_mode:
        raise ValueError("实测预算不符或已有计时报告")
    lines = [original.rstrip(), "", "[benchmark]"]
    lines.extend(f"{key} = {json.dumps(value, allow_nan=False)}" for key, value in measurement.items())
    return "\n".join(lines) + "\n"


def sample_counts(frames: list[Message], threshold: int, unroll: int) -> dict[str, int]:
    """统计达到策略门槛的实走手数，及每个起点各展开一次时的有效标签数。终局仅有价值。"""
    visits = qualified = policy = value = 0
    for game in frames:
        moves = game["moves"]
        for i, move in enumerate(moves):
            count = move["total"]
            visits += count
            if count >= threshold:
                qualified += 1
                policy += min(i + 1, unroll + 1)
            value += min(unroll + 1, len(moves) - i + 1)
    return dict(visits=visits, qualified_moves=qualified, policy_labels=policy, value_labels=value)


async def benchmark(name: str, config_file: Path, groups: int = 3, updates: int = 3) -> None:
    """连续采集至少 groups 组。需要训练时用同一配置补足池，再测更新、切换和恢复。

    每组为 parallel_games 盘。连续完成全部更新后再探测，避免提前卸载优化器。
    独立批次使用持久采集序号，更新记录全库水位且不推进循环计划。
    需要补池而整组无起点时抛 RuntimeError，保留已提交棋谱。测量使用引擎配置的固定认输设置。
    """
    if groups < 1 or updates < 0:
        raise ValueError("groups 须为正，updates 不能为负")
    with locked_experiment(name, new=True) as exp:
        cfg, checked = await benchmark_config(exp.root, config_file)
        settings = cfg.engine_settings
        with open_database(exp, create=True) as store, EventLog(exp.root / "events.jsonl") as log:
            def report(kind: str, **data: object) -> None:
                log.write(kind, data)
                print(kind, json.dumps(data, allow_nan=False), flush=True)

            async with open_engine(exp.root, settings, log.trace, writer_fd=exp.writer_fd) as engine:
                status = _result(await engine.request("status"))
                search = status["settings"]["by_size"][str(cfg.board_size)]
                n = search["parallel_games"]
                report("warmup", policy_threshold=status["min_policy_visits"],
                       **await probe_roots(engine, [[] for _ in range(n)]))
                windows = slow = count = policy_labels = 0
                seconds = train_seconds = 0.0
                while count < groups or (updates and windows < cfg.required_windows):
                    turn = store.new_round(status["model_version"], status["model_step"], n, [], cfg.board_size)
                    serial = store.reserve(turn.id)
                    delivery = GameDelivery(store, status["model_step"], log.write, turn, serial,
                                            options=search, version=status["model_version"])
                    traces = []
                    commit_times = []

                    def receive(event: Message) -> None:
                        delivery.receive(event)
                        commit_times.append(monotonic())
                        if "encoder_trace" in event:
                            traces.append(event["encoder_trace"])

                    start = monotonic()
                    reply = await engine.request(
                        "selfplay", games=n, board_size=cfg.board_size, collection_id=serial,
                        trial_resign=True, on_event=receive,
                    )
                    delivery.finish(reply)
                    end = monotonic()
                    elapsed = end - start
                    info = _result(reply)
                    if info["completed_games"] != n or len(delivery.committed) != n:
                        raise RuntimeError("未完成整组采棋")
                    moves = sum(g["move_count"] for g in delivery.committed)
                    check_cache(info)
                    # 认输前的最后一次搜索没有实际落子，故只核对落子对应的 simulations。
                    counts = sample_counts(replay(delivery.committed), status["min_policy_visits"],
                                           settings["training"]["unroll"])
                    policy_labels += counts["policy_labels"]
                    mixed = search["budget_mode"] == "mixed"
                    if counts["visits"] != info["simulations"] or (
                        mixed and delivery.fast_moves + delivery.slow_moves != moves
                    ):
                        raise RuntimeError("棋谱手数或访问计数与实际搜索不符")
                    if search["trace_encoder"]:
                        if len(traces) != n:
                            raise RuntimeError("缺少整盘 Encoder 轨迹")
                        report("cache_report", **cache_report(traces, n, info["encoder_cache"]["row_bytes"]))
                    windows += moves
                    seconds += elapsed
                    slow += delivery.slow_moves
                    count += 1
                    report("timed_games", group=count, collection_id=serial, round_id=turn.id,
                           seconds=elapsed, windows=moves, windows_per_second=moves / elapsed,
                           qualified_moves_per_second=counts["qualified_moves"] / elapsed, **counts,
                           last_four_seconds=end - (commit_times[-5] if n > 4 else start),
                           last_game_seconds=end - (commit_times[-2] if n > 1 else start),
                           slow_moves=delivery.slow_moves, fast_moves=delivery.fast_moves,
                           backups_per_second=info["root_backups"] / elapsed, **info)
                    if updates and count >= groups and not moves and windows < cfg.required_windows:
                        raise RuntimeError(f"{cfg.board_size} 路整组未产生可抽起点，现有 {windows}，需要 {cfg.required_windows}")
                if updates:
                    pools = await refill_from_database(engine, store, cfg)
                    progress = dict(game_id=store.latest_game_id(), plan_steps=0)
                    report("timed_pool", **pools[cfg.board_size])
                    for step in range(1, updates + 1):
                        start = monotonic()
                        trained = _result(await engine.request("train", board_size=cfg.board_size, steps=1,
                                                               progress=progress))
                        elapsed = monotonic() - start
                        if trained["model_step"] != step or trained["completed_steps"] != 1:
                            raise RuntimeError(f"训练未完成 {trained}")
                        train_seconds += elapsed
                        report("timed_update", step=step, seconds=elapsed)
                    report("after_update_probe", **await probe_roots(engine, [[] for _ in range(n)]))
                saved = _result(await engine.request("save_and_quit"))
                snapshot = Snapshot.check(exp.root, cfg, saved)
                if (snapshot.model_step, snapshot.plan_steps, snapshot.game_id) != (
                    updates, 0, store.latest_game_id() if updates else 0
                ):
                    raise RuntimeError("基准快照步数或棋谱水位不符")
                publish(exp.root, cfg, snapshot, None)
            if updates:
                async with open_engine(exp.root, settings, log.trace, writer_fd=exp.writer_fd) as engine:
                    await load(engine, exp.root, cfg, latest(exp.root, cfg), collect=False)
                    restored = await refill_from_database(engine, store, cfg)
                    if restored != pools:
                        raise RuntimeError("恢复后经验池状态不一致")
                    report("restored", **_result(await engine.request("save_and_quit")))
            measurement = dict(games=n * count, updates=updates, collection_seconds=seconds,
                               training_seconds=train_seconds, windows_per_second=windows / seconds,
                               slow_moves_per_second=slow / seconds, policy_labels_per_second=policy_labels / seconds,
                               board_size=cfg.board_size, seconds_per_game=seconds / (n * count),
                               budget_mode=search["budget_mode"])
            if updates:
                measurement["seconds_per_update"] = train_seconds / updates
            report("benchmark_summary", **measurement)
            original = (exp.root / "config.toml").read_text(encoding="utf8")
            measured = measured_config(original, measurement, budget_mode=checked["budget_mode"])
            (exp.root / "measured.toml").write_text(measured, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--updates", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(benchmark(args.name, args.config, args.groups, args.updates))
