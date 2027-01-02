"""用标准库复核固定根计时、整批采训、重复更新和选边。"""

import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("数据")


def read(name: str) -> list[dict[str, str]]:
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fixed() -> None:
    """同一组先对每个进程的三次计时取中位数。另算每版全部十二次的总耗时。"""
    records, inputs = read("fixed"), read("inputs")
    assert len(records) == 96
    assert sorted(r["input"] for r in inputs) == ["13", "19", "9", "9-64"]
    versions = read("versions")
    assert [v["version"] for v in versions] == ["old", "new"]
    assert versions[0]["config_hash"] == versions[1]["config_hash"]
    assert {r["weights"] for r in inputs} == {r["initial_sha256"] for r in versions} == {inputs[0]["weights"]}
    for source in inputs:
        name = source["input"]
        path = DATA.parents[1] / "自博弈加速" / "数据" / (name + ".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["roots"]
        side = name.split("-")[0]
        slots = {"9": "32", "9-64": "64", "13": "8", "19": "8"}[name]
        rows = [r for r in records if (r["side"], r["slots"]) == (side, slots)]
        assert len(rows) == 24
        for row in rows:
            assert sum(map(int, row["depth_counts"].split())) == int(row["root_backups"]) == 600 * int(slots)
            assert int(row["graph_batches"]) > 0
        assert len({(r["depth_counts"], r["predictions"], r["dynamics"], r["encoded"]) for r in rows}) == 1
        totals = [0.0, 0.0]
        changes = []
        for pair in "abcd":
            medians = []
            for i, version in enumerate(("old", "new")):
                group = [r for r in rows if r["version"] == version and r["pair"] == pair]
                assert [r["repeat"] for r in group] == ["1", "2", "3"]
                seconds = [float(r["seconds"]) for r in group]
                medians.append(median(seconds))
                totals[i] += sum(seconds)
            changes.append(medians[1] / medians[0] - 1)
        print(name, "各对中位数变化", *(f"{v:+.2%}" for v in changes),
              "合计秒数", *(f"{s:.3f}" for s in totals), f"变化 {totals[1]/totals[0]-1:+.2%}")


def mixed() -> None:
    """先逐批核对工作量，再取第 6 至第 12 步的完整运行区间。"""
    for version in ("old", "new"):
        batches = [r for r in read("collections") if r["version"] == version]
        steps = [r for r in read("training") if r["version"] == version]
        intervals = {r["phase"]: r for r in read("intervals") if r["version"] == version}
        assert [int(b["model_step"]) for b in batches] == [0, 0, 6]
        assert [int(b["collection_id"]) for b in batches] == [1, 2, 3]
        assert set(intervals) == {"first_update", "cycle", "exit", "total"}
        for b in batches:
            assert (b["slots"], b["committed"], b["resignations"]) == ("32", "160", "0")
            assert b["actual_cache"] == "branch_a" and int(b["graph_batches"]) > 0
            fast, slow = int(b["fast_moves"]), int(b["slow_moves"])
            assert fast + slow == int(b["moves"]) and fast * 100 + slow * 600 == int(b["root_backups"])
        assert [int(s["step"]) for s in steps] == list(range(1, 13))
        assert [int(s["game_id"]) for s in steps] == [320] * 6 + [480] * 6
        last = batches[-1]
        for clock in ("seconds", "wall_seconds"):
            collect = float(last[clock])
            train = sum(float(s[clock]) for s in steps[6:])
            cycle = float(intervals["cycle"][clock])
            assert cycle >= collect + train > 0
            print(f"{version} {clock} 每秒 {int(last['moves'])/collect:.2f} 手，达标 {int(last['slow_moves'])/collect:.2f} 手，"
                  f"采棋 {collect:.2f} 训练 {train:.2f} 其余 {cycle-collect-train:.2f} 整轮 {cycle:.2f} 秒")


def draws() -> None:
    """从留存的随机字和实际棋谱重算预算及抽样，不依赖 C++ 的分布实现。"""
    pairs = read("pairs")
    assert [r["collection_id"] for r in pairs] == ["1", "2", "3"]
    for i, pair in enumerate(pairs):
        hashes = {r["records_sha256"] for r in read("collections") if r["collection_id"] == pair["collection_id"]}
        assert (len(hashes) == 1) == (int(pair["records"]) == 160) == (i < 2)
        assert 0 <= int(pair["records"]) <= int(pair["moves"]) <= int(pair["black_result"]) <= 160
    cases = json.loads((DATA / "draws.json").read_bytes())
    assert len(cases) == 4
    for r in cases:
        action, *pairs = r["record"].split()
        counts = {int(k): int(v) for k, v in (p.split(":") for p in pairs)}
        assert sum(counts.values()) == (600 if int(r["budget_word"]) < 2**62 else 100)
        temperature = 0.5 + 0.5 * 2 ** (-len(r["previous"]) / 18)
        weights = {k: v ** (1 / temperature) for k, v in counts.items()}
        total = math.fsum(weights.values())
        u = int(r["move_word"]) / 2**64
        lo = 0.0
        for candidate in sorted(weights):
            hi = lo + weights[candidate] / total
            if lo <= u < hi:
                assert int(action) == candidate
                print(r["opening"], r["version"], f"{u:.9f} 落在 [{lo:.9f}, {hi:.9f})，实走 {candidate}")
                break
            lo = hi
        else:
            raise AssertionError(r)


def repeated() -> None:
    """同一份 480 盘输入上重算同版和跨版差值。输出最大观测值，不规定长期误差上限。"""
    runs = ["old-a", "new-a", "new-b", "old-b"]
    measurements = read("repeated")
    reference = [r for r in read("training") if r["version"] == "old"]
    assert len(measurements) == 48
    peaks = {(group, key): 0.0 for group in ("同版", "跨版") for key in ("loss", "gradient_norm")}
    for i in range(1, 13):
        step = [r for r in measurements if int(r["step"]) == i]
        assert [r["version"] for r in step] == runs
        labels = {(r["game_id"], r["policy_count"], r["value_count"]) for r in [*step, reference[i - 1]]}
        assert len(labels) == 1
        for a, b in combinations(step, 2):
            group = "同版" if a["version"].split("-")[0] == b["version"].split("-")[0] else "跨版"
            for key in ("loss", "gradient_norm"):
                diff = abs(float(a[key]) - float(b[key]))
                assert math.isfinite(diff)
                peaks[group, key] = max(peaks[group, key], diff)
    for (group, key), peak in peaks.items():
        print(group, key, f"最大绝对差 {peak:.4g}")
    weights = read("weights")
    assert len(weights) == 18
    for step in ("1", "6", "12"):
        rows = [r for r in weights if r["step"] == step]
        assert {(r["left"], r["right"]) for r in rows} == set(combinations(runs, 2))
        for same in (True, False):
            group = "同版" if same else "跨版"
            values = [float(r["relative_l2"]) for r in rows
                      if (r["left"].split("-")[0] == r["right"].split("-")[0]) == same]
            assert all(math.isfinite(v) and v >= 0 for v in values)
            print(step, group, f"参数相对 L2 差 {min(values):.4g} 到 {max(values):.4g}")


def decisions() -> None:
    """对每份权重分别核对两版选边摘要，再从一次受控分歧的前两条候选复算 PUCT。"""
    probes = read("probes")
    assert len(probes) == 4 and {r["input"] for r in probes} == {"9"}
    assert len({r["model_sha256"] for r in probes}) == 2
    for source in ("old-a", "new-a"):
        pair = [r for r in probes if r["source"] == source]
        assert [r["engine"] for r in pair] == ["old", "new"]
        assert all(pair[0][k] == pair[1][k] for k in pair[0] if k != "engine")
        counts = list(map(int, pair[0]["depth_counts"].split()))
        assert sum(counts) == 32 * 600
        assert sum(i * n for i, n in enumerate(counts)) == int(pair[0]["edges"])
        print(source, "两版选边记录相同", pair[0]["edges"], "次")
    selection = read("selection")
    roots = json.loads((DATA.parents[1] / "自博弈加速" / "数据" / "9.json").read_bytes())
    assert len(selection) == 4
    location = ("input", "index", "root", "ply", "simulation", "depth", "node", "parent_visits")
    assert len({tuple(r[k] for k in location) for r in selection}) == 1
    first = selection[0]
    assert first["input"] == "9" and first["node"] == first["depth"] == "0"
    assert len(roots[int(first["root"])]) == int(first["ply"])
    assert int(first["simulation"]) == 1 + int(first["parent_visits"]) <= 600
    assert selection[0]["action"] != selection[2]["action"]
    assert [(r["action"], r["visits"]) for r in selection[:2]] == [
        (r["action"], r["visits"]) for r in reversed(selection[2:])
    ]
    for source in ("old-a", "new-a"):
        pair = [r for r in selection if r["source"] == source]
        assert [r["rank"] for r in pair] == ["chosen", "second"]
        scores = []
        for row in pair:
            n, k = int(row["parent_visits"]), int(row["visits"])
            base = float(row["q"] if k else row["fpu"])
            factor = math.sqrt(n) * (1.25 + math.log1p((n + 1) / 19652))
            score = base + factor * float(row["prior"]) / (1 + k)
            assert abs(score - float(row["score"])) < 1e-12
            scores.append(score)
        assert scores[0] >= scores[1]
        print(source, "选中", pair[0]["action"], "次选", pair[1]["action"], f"分差 {scores[0]-scores[1]:.6g}")


if __name__ == "__main__":
    fixed()
    mixed()
    draws()
    repeated()
    decisions()
