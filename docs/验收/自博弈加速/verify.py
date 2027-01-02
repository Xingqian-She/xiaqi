"""只读复核本报告的固定根、配对和采训区间。使用 Python 3.11+ 标准库。"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

DATA = Path(__file__).with_name("数据")


def rows(name: str) -> list[dict[str, str]]:
    """按原始字符串读取表格。双时钟分列保留，微秒舍入可能带来 1 微秒误差。"""
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        if "clock_delta_seconds" in row:
            difference = float(row["seconds"]) - float(row["wall_seconds"])
            assert abs(difference - float(row["clock_delta_seconds"])) < 2e-6, (name, row)
    return records


def fixed_roots() -> None:
    """核验四份输入和每组三次计时，打印正式 9 路设置的中位数及合计变化。"""
    sources = {r["source"]: r["sha256"] for r in rows("sources")}
    for name, count in (("9", 32), ("9-64", 64), ("13", 8), ("19", 8)):
        raw = (DATA / (name + ".json")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sources["roots-" + name], name
        assert len(json.loads(raw)) == count, name

    groups = defaultdict(list)
    fields = ("stage group version step side roots budget slots threshold wait_rounds "
              "board_impl mcts_selection cache cuda_graphs").split()
    for row in rows("fixed"):
        assert int(row["backups"]) == int(row["roots"]) * int(row["budget"]), row
        groups[tuple(row[k] for k in fields)].append(row)
    assert len(groups) == 66
    for group in groups.values():
        assert sorted(r["repeat"] for r in group) == ["1", "2", "3"], group
    print("固定输入 4 份，固定根 66 组 × 3 次")
    for step in ("0", "12"):
        for budget in ("100", "600"):
            totals = []
            for version, board, graph in (("6f72ea8", "reference", "False"), ("final", "fast", "True")):
                selection = dict(stage="final", version=version, step=step, side="9", roots="32",
                                 budget=budget, slots="32", threshold="4", wait_rounds="8", board_impl=board,
                                 mcts_selection="full", cache="branch_a", cuda_graphs=graph)
                samples = [[float(r["seconds"]) for r in group] for _, group in sorted(groups.items())
                           if selection.items() <= group[0].items()]
                assert len(samples) == 2, (version, step, budget)
                totals.append(sum(map(sum, samples)))
                print(f"Step {step} 预算 {budget} {version} 中位秒数", *(round(median(s), 3) for s in samples))
            print(f"六次合计变化 {totals[1] / totals[0] - 1:+.1%}")


def mixed_runs() -> None:
    """按运行、权重步数和采集序号关联批次。用合计手数除以合计秒数。"""
    records = rows("collections")
    batches = {(r["run"], r["model_step"], r["collection_id"]): r for r in records}
    assert len(batches) == len(records) == 35
    for row in batches.values():
        fast, slow = int(row["fast_moves"]), int(row["qualified_moves"])
        assert fast + slow == int(row["moves"]), row
        assert 100 * fast + 600 * slow == int(row["root_backups"]), row

    pairs = rows("pairs")
    assert len(pairs) == 52
    for pair in pairs:
        for run in (pair["run_a"], pair["run_b"]):
            batch = batches[run, pair["model_step"], pair["collection_id"]]
            assert batch["committed"] == pair["games"], pair
        assert (pair["sha256_a"] == pair["sha256_b"]) == (pair["same_records"] == pair["games"]), pair

    steps = rows("mixed-training")
    intervals = {(r["run"], r["kind"]): r for r in rows("intervals")}
    exits = {r["run"]: r for r in rows("exits")}
    assert (len(steps), len(intervals), len(exits)) == (72, 12, 6)
    times = []
    for version in ("6f72ea8", "final"):
        runs = [r for r in batches.values() if r["mode"] == "mixed" and r["version"] == version
                and r["model_step"] == "6" and r["collection_id"] == "3"]
        assert len(runs) == 3
        cycles = []
        for batch in runs:
            run = batch["run"]
            assert batch["committed"] == "160" and batch["slots"] == "32"
            training = {int(r["model_step"]): r for r in steps if r["run"] == run}
            assert set(training) == set(range(1, 13)), run
            for step, row in training.items():
                assert int(row["game_id"]) == (320 if step <= 6 else 480), row
            first, cycle = intervals[run, "first_update"], intervals[run, "cycle"]
            assert (first["collections"], first["updates"]) == ("2", "1")
            assert (cycle["collections"], cycle["updates"]) == ("1", "6")
            elapsed = float(cycle["seconds"])
            timing = exits[run]
            assert timing["model_step"] == "12" and timing["committed"] == "480"
            for clock in ("seconds", "wall_seconds"):
                duration = float(cycle[clock])
                assert abs(float(timing["cycle_" + clock]) - duration) < 2e-6
                rest = float(timing["after_step12_" + clock])
                assert abs(float(timing["cycle_to_finish_" + clock]) - rest - duration) < 2e-6
            train = sum(float(training[i]["seconds"]) for i in range(7, 13))
            collect = float(batch["seconds"])
            print(f"{run} 采棋 {collect:.2f} 训练 {train:.2f} 其余 {elapsed-collect-train:.2f} 整轮 {elapsed:.2f} 秒")
            cycles.append(elapsed)
        times.append(fmean(cycles))
        seconds = sum(float(r["seconds"]) for r in runs)
        moves = sum(int(r["moves"]) for r in runs)
        qualified = sum(int(r["qualified_moves"]) for r in runs)
        print(f"{version} 平均 {times[-1]:.2f} 秒，每秒 {moves/seconds:.2f} 手，达标 {qualified/seconds:.2f} 手")
    print(f"平均用时减少 {1 - times[1] / times[0]:.2%}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("复核依赖断言，请勿使用 python -O")
    fixed_roots()
    mixed_runs()
