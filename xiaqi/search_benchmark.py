"""按原始 TOML 在固定合法历史上重复搜索。相同种子和前缀用于不同配置的独立实验。"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median

from .benchmark import benchmark_config, probe_roots
from .checkpoints import Snapshot, publish
from .engine_client import open_engine, result
from .events import Elapsed, EventLog
from .experiment import DEFAULT_CONFIG, locked_experiment


async def benchmark(name: str, source: Path, prefixes: Path | None, repeats: int) -> None:
    """新实验从第零步开始。只预热一次，逐次记录双时钟计时和峰值，结束时保留完整快照。

    prefixes 为 JSON 二维动作数组，每个并发槽一个非终局起点，缺省全空盘。
    预算、深度、缓存和 profile_search 全部来自 source。非法参数、回传或缓存计数异常会报错。
    """
    if repeats < 1:
        raise ValueError("至少需要一次测量")
    with locked_experiment(name, new=True) as exp:
        cfg, search = await benchmark_config(exp.root, source)
        n = search["parallel_games"]
        roots = json.loads(prefixes.read_bytes()) if prefixes else [[] for _ in range(n)]
        if not isinstance(roots, list) or len(roots) != n or not all(isinstance(p, list) for p in roots):
            raise ValueError("前缀数量须等于并发盘数")
        with EventLog(exp.root / "events.jsonl") as log:
            async with open_engine(exp.root, cfg.engine_settings, log.trace, writer_fd=exp.writer_fd) as engine:
                warmup = await probe_roots(engine, roots)
                times = []
                for _ in range(repeats):
                    timer = Elapsed()
                    data = await probe_roots(engine, roots)
                    interval = timer.measure("固定根搜索")
                    times.append(interval["seconds"])
                    if data["root_backups"] != warmup["root_backups"] or data["prepared_roots"] != n:
                        raise RuntimeError("同种子根搜索预算不一致")
                    log.write("probe", dict(**interval, **data))
                seconds = median(times)
                summary = dict(seconds=seconds, repetitions=times,
                               backups_per_second=data["root_backups"] / seconds, **data)
                log.write("probe_summary", summary)
                print(json.dumps(summary, allow_nan=False), flush=True)
                saved = result(await engine.request("save_and_quit"))
                publish(exp.root, cfg, Snapshot.check(exp.root, cfg, saved), None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prefixes", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(benchmark(args.name, args.config, args.prefixes, args.repeats))
