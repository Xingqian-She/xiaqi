"""从同一第零步档比较现有深度 5 和逐叶合法的分段搜索。在容器内按阶段运行。"""

import argparse
import asyncio
import copy
import hashlib
import json
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from statistics import median
from time import monotonic

from .benchmark import probe_roots
from .collection import GameDelivery
from .database import open_database
from .engine_client import Message, open_engine
from .engine_client import result as _result
from .events import EventLog
from .experiment import DEFAULT_CONFIG, locked_experiment, read_config
from .pool import refill_from_database

STAGES = ("baseline", "probe", "profile", "pilot", "final", "train")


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
    """按并发槽均分字节，计算同一轨迹逐手、逐盘去重下界和不同容量的模拟编码行数。"""
    if slots < 1 or row_bytes < 1:
        raise ValueError("并发槽数与单行字节数必须为正")
    per_hand = per_game = requests = 0
    for trace in traces:
        hand = set()
        for k in trace:
            if k == -1:
                per_hand += len(hand)
                hand.clear()
            else:
                hand.add(k)
                requests += 1
        per_hand += len(hand)
        per_game += len(set(trace) - {-1})
    sweep = []
    for mb in (16, 32, 64, 128, 256):
        capacity = (mb << 20) // slots // row_bytes
        for across in (False, True):
            for lru in (False, True):
                misses = shadow_misses(traces, capacity, across, lru)
                sweep.append(dict(mib=mb, rows_per_game=capacity, across=across, lru=lru, misses=misses))
    return dict(requests=requests, unique_per_hand=per_hand, unique_per_game=per_game, sweep=sweep,
                root_only=shadow_misses(traces, 1, False, False))


async def benchmark(name: str, stage: str, *, kv: bool, mib: int, across: bool, lru: bool) -> None:
    """一次独占一个实验，所有阶段复用 benchmark-initial.pt，采棋从请求计时至逐盘提交完成。

    probe、profile 需要先采集基线棋谱。pilot 只缓存真实根并记录轨迹，final 使用给定策略。
    train 在独立子目录更新一次。配置不匹配、引擎失败或计数不符时抛异常，保留已提交的记录。
    """
    if stage not in STAGES or not 0 <= mib <= 256:
        raise ValueError("无效的对照阶段或 Encoder 缓存容量")
    with locked_experiment(name, new=True) as exp:
        fresh = not (exp.root / "config.toml").exists()
        if not fresh and (not (exp.root/"benchmark-initial.pt").is_file() or (exp.root/"checkpoints/latest.json").exists()):
            raise ValueError("请使用独立性能实验，禁止复用训练目录")
        cfg = read_config(exp.root, new=fresh, source=DEFAULT_CONFIG if fresh else None)
        settings = copy.deepcopy(cfg.engine_settings)
        # 对照实验需要覆盖预算、深度等配置，不可作为正式实验恢复点。
        for key in cfg.identity:
            settings["engine"].pop(key)
        model = settings["model"]
        if ((model["encoder_layers"], model["decoder_layers"], model["width"], model["heads"], model["ffn_width"])
                != (32, 4, 768, 12, 2112) or settings["training"]["mini_batch_size"] != 32
                or settings["selfplay"]["parallel_games"] != 32 or settings["engine"]["device"] != "cuda"):
            raise ValueError("正式对照需要独立的 32/4、768 宽、12 头、FFN 2112、mini-batch 32、32 盘 CUDA 实验")
        n = settings["selfplay"]["parallel_games"]
        settings["selfplay"].update(resign_enabled=False, budget_mode="mixed", fast_budget=100, slow_budget=400,
                                    slow_probability=.2, root_noise_fraction=.25, root_noise_concentration=10.)
        path = exp.root / "benchmark-initial.pt"
        with EventLog(exp.root / "events.jsonl") as log, open_database(exp, create=True) as store:
            if not path.exists():
                async with open_engine(exp.root, settings, log.trace, writer_fd=exp.writer_fd) as engine:
                    saved = _result(await engine.request("save_and_quit"))
                    (exp.root/saved["path"]).replace(path)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()

            def report(kind: str, **data: object) -> None:
                payload = dict(stage=stage, checkpoint_sha256=digest, **data)
                log.write(kind, payload)
                print(kind, json.dumps(payload, ensure_ascii=False), flush=True)

            @asynccontextmanager
            async def engine_for(*, train=False, **options):
                chosen = copy.deepcopy(settings)
                chosen["selfplay"].update(options)
                work = exp.root
                if train:
                    chosen["pool"]["min_train_windows"] = chosen["training"]["batch_size"]
                    work = exp.root / "training-check"
                    work.mkdir(exist_ok=True)
                async with open_engine(work, chosen, log.trace, writer_fd=exp.writer_fd) as engine:
                    info = _result(await engine.request("load_checkpoint", path=str(path), mode="resume" if train else "weights"))
                    if info["model_step"] != 0:
                        raise ValueError("对照权重必须来自第 0 步")
                    yield engine
                    _result(await engine.request("save_and_quit"))

            deep = dict(segment_length=5, max_depth=0, use_kv_cache=kv, encoder_cache_bytes=mib << 20,
                        cache_across_moves=across, cache_lru=lru)
            if stage == "train":
                async with engine_for(train=True) as engine:
                    await refill_from_database(engine, store, cfg)
                    start = monotonic()
                    result = _result(await engine.request("train", steps=1))
                    if result["completed_steps"] != 1:
                        raise RuntimeError("insufficient committed training windows")
                    report("search_training_update", seconds=monotonic()-start, **result)
                return
            if stage in ("probe", "profile"):
                # 取这次实验最早提交的基线棋谱，以后追加的对局不会更换探针起点。
                page = list(reversed(deque((g for page in store.pages(n) for g in page), maxlen=n)))
                if len(page) != n:
                    raise ValueError("run the baseline collection before the fixed-position probe")
                prefixes = []
                for i, game in enumerate(page):
                    moves = [int(line.split()[0]) for line in game["record_text"].splitlines()]
                    prefixes.append(moves[:(len(moves)-1)*(i % 3)//2])
                if stage == "profile":
                    async with engine_for(**deep, profile_search=True) as engine:
                        await probe_roots(engine, prefixes)
                        report("search_profile", options=deep, **await probe_roots(engine, prefixes))
                    return
                # 物理批量、分支 KV、全树深度分别做单因素对照。
                for batch, cached, depth in [(n, False, 0), (n, True, 0), (1, False, 0), (n, False, 5)]:
                    opts = {**deep, "use_kv_cache": cached, "max_depth": depth, "inference_batch_size": batch}
                    async with engine_for(**opts) as engine:
                        await probe_roots(engine, prefixes)
                        times = []
                        for _ in range(3):
                            start = monotonic()
                            result = await probe_roots(engine, prefixes)
                            times.append(monotonic()-start)
                        report("search_probe", options=opts, seconds=median(times), repetitions=times, **result)
                return
            options = deep
            if stage == "baseline":
                options = dict(benchmark_baseline=True, segment_length=0, max_depth=5, use_kv_cache=True)
            elif stage == "pilot":
                options = {**deep, "encoder_cache_bytes": n*82*settings["model"]["width"]*4, "trace_encoder": True}
            traces = []
            async with engine_for(**options) as engine:
                await probe_roots(engine, [[] for _ in range(n)])
                delivery = GameDelivery(store, 0, log.write)

                def receive(event: Message) -> None:
                    delivery.receive(event)
                    if "encoder_trace" in event:
                        traces.append(event["encoder_trace"])

                start = monotonic()
                reply = await engine.request("selfplay", games=n, on_event=receive)
                delivery.finish(reply)
                seconds = monotonic()-start
                result = _result(reply)
                if result["completed_games"] != n:
                    raise RuntimeError("incomplete comparison arm")
                moves = sum(g["move_count"] for g in delivery.committed)
                if (delivery.fast_moves + delivery.slow_moves != moves or
                        result["root_backups"] != 100*delivery.fast_moves + 400*delivery.slow_moves):
                    raise RuntimeError("棋谱手数或根回传数与实际抽取的预算不符")
                cache = result["encoder_cache"]
                encoded = result["forwards"]["encoder"]["samples"]
                if encoded != cache["requests"] - cache["hits"] or cache["peak_bytes"] > cache["limit_bytes"]:
                    raise RuntimeError("Encoder 前向行数或缓存字节计数不符")
                report("search_timed_games", seconds=seconds, moves=moves,
                       fast=delivery.fast_moves, slow=delivery.slow_moves, options=options, **result)
            if stage == "pilot":
                if len(traces) != n:
                    raise RuntimeError("缺少整盘 Encoder 轨迹")
                sweep = cache_report(traces, n, 82*settings["model"]["width"]*4)
                if sweep["requests"] != cache["requests"] or sweep["root_only"] != encoded:
                    raise RuntimeError("逐盘轨迹回放与 GPU 的实际编码行数不符")
                report("search_cache_sweep", **sweep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--kv", action="store_true")
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--across", action="store_true")
    parser.add_argument("--lru", action="store_true")
    args = parser.parse_args()
    asyncio.run(benchmark(args.name, args.stage, kv=args.kv, mib=args.mib, across=args.across, lru=args.lru))
