"""在独立实验里复现首训配置的分支缓存对照和每轮耗时选型。"""

import argparse
import asyncio
import copy
import json
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

import tomllib

from .collection import GameDelivery
from .database import open_database
from .engine_client import EngineClient, Message, open_engine
from .engine_client import result as _result
from .events import EventLog
from .experiment import locked_experiment, read_config
from .pool import refill_from_database


async def probe_roots(engine: EngineClient, prefixes: list[list[int]]) -> Message:
    """各合法历史只搜索一个真实根，返回计数，不消耗正式采棋种子或交付棋谱。

    引擎须空闲，历史从空盘起算且未终局。引擎拒绝请求时抛 RuntimeError。
    """
    return _result(await engine.request("search_probe", prefixes=prefixes))


def measured_config(original: str, measurement: Message) -> str:
    """保留实验 TOML 其余设置，写入本次预算与实测段。训练门槛交给引擎按预算推导。"""
    result = []
    section = ""
    for line in original.splitlines():
        setting = line.partition("#")[0].strip()
        if setting.startswith("["):
            section = setting
            if section == "[selfplay]":
                result.extend((line, f'budget_mode = "{measurement["budget_mode"]}"'))
                continue
        key = setting.partition("=")[0].strip()
        if (section == "[benchmark]" or (section == "[selfplay]" and key == "budget_mode")
                or (section == "[training]" and key == "min_policy_visits")):
            continue
        result.append(line)
    result.extend(("", "[benchmark]"))
    result.extend(f"{key} = {json.dumps(value, allow_nan=False)}" for key, value in measurement.items())
    text = "\n".join(result) + "\n"
    if tomllib.loads(text)["selfplay"]["budget_mode"] != measurement["budget_mode"]:
        raise ValueError("measured selfplay budget did not match timing result")
    return text


async def benchmark(name: str, config_file: Path, fill_budget: int = 400) -> None:
    """用同一第零步档、32 盘并发配置分别测等量根搜索、完整对局和三个更新。

    fill_budget 仅用于独立库中额外的开训样本，不计入采棋折算。新实验独占运行，失败保留日志。
    """
    if fill_budget < 1:
        raise ValueError("fill_budget must be positive")
    with locked_experiment(name, new=True) as exp:
        if (exp.root / "config.toml").exists():
            raise ValueError("请使用新基准实验名")
        cfg = read_config(exp.root, new=True, source=config_file)
        settings = copy.deepcopy(cfg.engine_settings)
        # 对照实验需要覆盖预算、深度等配置，不可作为正式实验恢复点。
        for key in cfg.identity:
            settings["engine"].pop(key)
        settings.pop("benchmark", None)
        settings["selfplay"].update(budget_mode="fixed", fixed_budget=400)
        settings["training"]["min_policy_visits"] = 1
        concurrency = settings["selfplay"]["parallel_games"]
        with open_database(exp, create=True) as store, EventLog(exp.root / "events.jsonl") as log:
            async with open_engine(exp.root, settings, log.trace, writer_fd=exp.writer_fd) as engine:
                source = _result(await engine.request("save"))["path"]
                _result(await engine.request("save_and_quit"))

            @asynccontextmanager
            async def opened(mode="weights", **options):
                chosen = copy.deepcopy(settings)
                chosen["selfplay"].update(options)
                log.write("benchmark_engine", {"mode": mode, "config": chosen})
                async with open_engine(exp.root, chosen, log.trace, writer_fd=exp.writer_fd) as client:
                    _result(await client.request("load_checkpoint", path=source, mode=mode))
                    yield client
                    _result(await client.request("save_and_quit"))

            def report(kind: str, data: Message) -> None:
                log.write(kind, data)
                print(kind, json.dumps(data), flush=True)

            comparison = {}
            empty_boards = [[] for _ in range(concurrency)]
            for cached in (False, True):
                # 保持原棋规上限，否则逐叶重放会在深度 1 就终局，无法测量分支推理。
                async with opened(use_kv_cache=cached) as engine:
                    await probe_roots(engine, empty_boards)
                    start = monotonic()
                    result = await probe_roots(engine, empty_boards)
                    seconds = monotonic() - start
                    rate = result["root_backups"] / seconds
                    report("cache_comparison", {**result, "cached": cached, "seconds": seconds,
                                                "simulations_per_second": rate})
                    prefix = "cached" if cached else "full"
                    comparison[f"{prefix}_simulations_per_second"] = rate
                    for key in ("peak_allocated_bytes", "peak_reserved_bytes", "allocated_after_release"):
                        if key in result:
                            comparison[f"{prefix}_{key}"] = result[key]

            async def collect(engine: EngineClient) -> int:
                delivery = GameDelivery(store, 0, log.write)
                reply = await engine.request("selfplay", games=concurrency, on_event=delivery.receive)
                delivery.finish(reply)
                if _result(reply)["completed_games"] != concurrency:
                    raise RuntimeError("incomplete timing batch")
                return sum(g["move_count"] for g in delivery.committed)

            async with opened(use_kv_cache=True) as engine:
                start = monotonic()
                windows = await collect(engine)
                collect_seconds = monotonic() - start
                report("timed_games", {"windows": windows, "games": concurrency, "seconds": collect_seconds})
            required = cfg.required_windows
            if windows < required:
                # 使用不同的子进程序列起点，补池棋谱不会重新播放已计时的批次。
                settings["engine"]["seed"] += 1
                if "selfplay_seed" in settings["engine"]:
                    settings["engine"]["selfplay_seed"] += 1
                async with opened(use_kv_cache=True, fixed_budget=fill_budget) as engine:
                    while windows < required:
                        windows += await collect(engine)
                        report("pool_fill", {"windows": windows, "fixed_budget": fill_budget})
            async with opened("resume", use_kv_cache=True) as engine:
                await refill_from_database(engine, store, cfg)
                start = monotonic()
                result = _result(await engine.request("train", steps=3))
                train_seconds = monotonic() - start
                if result["completed_steps"] != 3:
                    raise RuntimeError(f"incomplete training timing: {result}")
            collect_round = collect_seconds / concurrency * cfg.games_per_round
            train_round = train_seconds / 3 * cfg.train_steps_per_round
            budget = "mixed" if collect_round > train_round else "fixed"
            measurement = {"games": concurrency, "updates": 3, "collection_seconds": collect_seconds,
                           "training_seconds": train_seconds, "round_collection_seconds": collect_round,
                           "round_training_seconds": train_round, "fill_budget": fill_budget, "budget_mode": budget,
                           **comparison}
            report("budget_selection", measurement)
            # 计时实验保留原始配置；独立输出供正式 new --config 使用的实测配置。
            original = (exp.root / "config.toml").read_text(encoding="utf8")
            (exp.root / "measured.toml").write_text(measured_config(original, measurement), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--config", type=Path, default=Path("xiaqi/configs/first_train.toml"))
    parser.add_argument("--fill-budget", type=int, default=400)
    args = parser.parse_args()
    asyncio.run(benchmark(args.name, args.config, args.fill_budget))
