"""在 decoder-mcts/ 执行 python -B -X utf8 -m reports.a800.recheck。只读 result/，重算报告的补充统计。"""

import math
import random
from collections import Counter, defaultdict
from statistics import fmean

from src.compare import verified
from src.files import HERE, Row, lines, require
from src.metrics import BOOTSTRAP_SEED, action_change, interval, percentile
from src.play import game_id


def grouped_mean(groups: dict[int, list[float]]) -> str:
    """逐行等权。抽整盘旧题或整对开局，分子、行数一起重采样，返回均值与百分位区间。"""
    units = [(math.fsum(values), len(values)) for _, values in sorted(groups.items())]
    require(bool(units) and all(n for _, n in units), "空分组")
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(10_000):
        totals, counts = zip(*rng.choices(units, k=len(units)))
        samples.append(sum(totals) / sum(counts))
    samples.sort()
    mean = math.fsum(x for x, _ in units) / sum(n for _, n in units)
    return f"{mean:.7f} [{percentile(samples, 0.025):.7f}, {percentile(samples, 0.975):.7f}]"


def split_ce(row: Row, i: int) -> tuple[float, float, float]:
    """旧题第 i 份预测的全动作 CE、合法质量惩罚、合法集 CE。用原始 log_p 独立核对分解。"""
    log_p = row["predictions"][i]["log_p"]
    penalty = -math.log(math.fsum(math.exp(log_p[a]) for a in row["legal"]))
    n = sum(count for _, count in row["label"])
    legal = -math.fsum(count * (log_p[a] + penalty) for a, count in row["label"]) / n
    full = row["metrics"][i]["ce"]
    require(math.isclose(full, penalty + legal, abs_tol=1e-12, rel_tol=1e-12), "旧题 CE 分解不符")
    return full, penalty, legal


def fork_pair(left: Row, right: Row, d: int) -> tuple[float, float, bool]:
    """同一根下两条实走路线。交集内重归一化，返回原配和互换的平均 TV、价值排序是否同向。"""
    common = sorted(set(left["legal"]) & set(right["legal"]))
    x, y = left["predictions"], right["predictions"]

    def policy(pred: Row) -> list[float]:
        weights = [math.exp(pred["log_p"][a]) for a in common]
        mass = math.fsum(weights)
        return [w / mass for w in weights]

    def tv(p: list[float], q: list[float]) -> float:
        return 0.5 * math.fsum(abs(a - b) for a, b in zip(p, q, strict=True))

    p, q, u, v = map(policy, (x[d], y[d], x[0], y[0]))
    product = (x[d]["v"] - y[d]["v"]) * (x[0]["v"] - y[0]["v"])
    require(product != 0, "本报告的分支排序未含并列")
    return (tv(p, u) + tv(q, v)) / 2, (tv(p, v) + tv(q, u)) / 2, product > 0


def diagnostics(games: dict[str, Row], n: int) -> None:
    """用 n 个主赛开局对与一批旧题，分别核对同根分支、沿用旧值、最近落点及标签拟合。"""
    splits = {}
    for i in range(n):
        a, b = (games[game_id("main", i, side)]["actions"] for side in (1, -1))
        splits[i] = next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)

    gains = defaultdict(lambda: defaultdict(list))
    choices = Counter()
    old = [[], []]
    recent = [[], []]
    roots, forks = {}, {}
    for r in lines(HERE / "result/diagnostics.jsonl"):
        gid, j = r["game"], r["ply"]
        if r["kind"] == "old":
            h, t = r["metrics"]
            choices[h["agree"], t["agree"]] += 1
            for i in (0, 1):
                old[i].append(split_ce(r, i))
            full, penalty, legal = (a - b for a, b in zip(old[0][-1], old[1][-1], strict=True))
            gains["全动作 CE"][gid].append(full)
            gains["合法质量惩罚"][gid].append(penalty)
            gains["合法 CE"][gid].append(legal)
            gains["原一致" if h["agree"] else "原分歧"][gid].append(legal)
            gains["旧题 Brier"][gid].append(h["brier"] - t["brier"])
            continue
        require(r["kind"] == "match", "a800 无时间留出批次")
        g = games[gid]
        require(r["action"] == g["actions"][j], "主赛诊断与实走不符")
        prefix = set(g["actions"][j - 5 : j]) - set(r["legal"])
        for values, d in zip(recent, (0, 5), strict=True):
            values.append(math.fsum(math.exp(r["predictions"][d]["log_p"][a]) for a in prefix))
        roots[gid, j] = (r["predictions"][0]["v"], r["metrics"][5]["brier"], r["z"])
        if 1 <= j - splits[g["opening"]] <= 5:
            forks[gid, j - splits[g["opening"]]] = r

    print("旧题首选是否与搜索一致 (H, T)", choices)
    for name, values in zip(("H", "T"), old, strict=True):
        print(name, "全动作 CE、惩罚、合法 CE", *map(fmean, zip(*values)))
    print("最近五手落点中当前非法的总概率，重看与推演", *map(fmean, recent))
    brier = []
    for (gid, j), (v0, b5, z) in roots.items():
        if j >= 10:
            stale = ((-roots[gid, j - 5][0] - z) / 2) ** 2
            actual = ((v0 - z) / 2) ** 2
            brier.append((stale, b5, actual))
            gains["沿用旧值减推演"][games[gid]["opening"]].append(stale - b5)
            gains["推演减重看"][games[gid]["opening"]].append(b5 - actual)
    print("相同位置数、沿用旧值、推演、重看 Brier", len(brier), *map(fmean, zip(*brier)))
    print("分岔前手数", Counter(splits.values()))
    for d in range(1, 6):
        pairs = [
            fork_pair(forks[game_id("main", i, 1), d], forks[game_id("main", i, -1), d], d) for i in range(n)
        ]
        direct, swap, same = zip(*pairs)
        diff = tuple(y - x for x, y, _ in pairs)
        print(
            d,
            "原配、互换、差区间、原配较近对数、价值同序对数及比例区间",
            fmean(direct),
            fmean(swap),
            interval(diff),
            sum(x > 0 for x in diff),
            sum(same),
            interval(tuple(map(float, same))),
        )
    print("开局 0000，五手后", pairs[0])
    for name, groups in gains.items():
        print(name, len(groups), sum(map(len, groups.values())), grouped_mean(groups))


def main() -> None:
    """先按原协议核验记录。输入、赛程或样本不符时报错，不加载模型，不改动运行产物。"""
    root = HERE / "result"
    manifest, summary = verified(root)
    require(
        manifest["input_hash"] == "e87f7483b4f70af9277f023dc3e29ec08712e786f7d65b4796872686a5416436"
        and manifest["suite"] == "full"
        and manifest["branches"],
        "需要 a800 完整赛程和分支续弈",
    )
    print("核验通过，任务与对战组数", len(manifest["done"]), len(summary["matches"]))
    scores = summary["matches"]["main"]["pairs"]
    keys = {o["id"]: tuple(o["key"][:2]) for o in lines(root / "openings.jsonl")}
    leave_out = [fmean(s for i, s in enumerate(scores) if keys[i] != k) for k in set(keys.values())]
    print("前两手对称类数、每次去掉一类后的范围", len(leave_out), min(leave_out), max(leave_out))
    games = {g["id"]: g for g in lines(root / "games.jsonl") if g["match"] == "main"}
    diagnostics(games, len(scores))

    gains = defaultdict(list)
    for r in lines(root / "branches.jsonl"):
        side = 1 if r["ply"] % 2 == 0 else -1
        outcomes = {o["action"]: side * o["black_result"] for o in r["outcomes"]}
        gains[games[r["game"]]["opening"]].append(action_change(r["decisions"][4], outcomes)["gain"])
    print("强制 B5 减 A", len(gains), sum(map(len, gains.values())), grouped_mean(gains))
    changed = Counter()
    for r in lines(root / "moves.jsonl"):
        if r["game"] in games and r["method"] == "B5" and r["action"] != r["root_choice"]:
            changed["全部"] += 1
            if not r["search"]["terminals"] and 81 not in (r["action"], r["root_choice"]):
                changed["没有终局且两着均非 pass"] += 1
    print("主赛改选", changed)


if __name__ == "__main__":
    main()
