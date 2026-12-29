"""只依赖标准库的配对计分、逐手审计与诊断。原始计数和均值的分母同时保留。"""

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

from .files import Row, require

BOOTSTRAP_SEED = 20261228


def agrees(x, y) -> bool:
    """同一份记录重算时仅容许跨平台 exp 和 Python 求和的末位误差。离散字段仍须精确。"""
    if type(x) is not type(y):
        return False
    if isinstance(x, float):
        return math.isfinite(x) and math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(agrees(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(agrees(a, b) for a, b in zip(x, y))
    return x == y


def percentile(ordered: list[float], p: float) -> float:
    """线性插值，坐标为 (n-1)p。"""
    i = (len(ordered) - 1) * p
    lo = int(i)
    return ordered[lo] + (i - lo) * (ordered[math.ceil(i)] - ordered[lo])


@lru_cache(maxsize=256)
def interval(pairs: tuple[float, ...]) -> list[float] | None:
    """每个元素是一个完整开局对或同开局两点之差。退化样本不写零宽区间。"""
    if len(set(pairs)) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(10000))
    return [percentile(means, p) for p in (0.025, 0.975)]


def score(games: list[Row], n: int) -> Row:
    """从黑方终局转换为左方得分。每个开局必须有且只有两种颜色各一盘。"""
    by_id = {(g["opening"], g["color"]): g for g in games}
    require(
        n > 0 and len(games) == len(by_id) == 2 * n and set(by_id) == {(i, c) for i in range(n) for c in (1, -1)},
        "换色缺盘、重复或开局错误",
    )

    def part(group: list[Row]) -> Row:
        wins = Counter(g["black_result"] * g["color"] for g in group)
        return dict(
            w=wins[1],
            d=wins[0],
            l=wins[-1],
            rate=(wins[1] + 0.5 * wins[0]) / len(group),
            win_rate=wins[1] / len(group),
            margin=fmean(g["color"] * g["black_margin"] for g in group),
            length=fmean(len(g["actions"]) for g in group),
            endings=dict(Counter(g["end_reason"] for g in group)),
        )

    pairs = [(2 + by_id[i, 1]["black_result"] - by_id[i, -1]["black_result"]) / 4 for i in range(n)]
    ci = interval(tuple(pairs))
    verdict = (
        "配对得分完全相同，区间退化"
        if ci is None
        else "左方有优势"
        if ci[0] > 0.5
        else "左方处于劣势"
        if ci[1] < 0.5
        else "证据不足"
    )
    return dict(
        **part(games),
        black=part([g for g in games if g["color"] == 1]),
        white=part([g for g in games if g["color"] == -1]),
        pairs=pairs,
        ci95=ci,
        verdict=verdict,
        counts=[pairs.count(v / 4) for v in range(5)],
    )


def value_change(v0: float, v: float, z: int) -> Row:
    """对真实续弈结果 z 的描述性误差。和棋不参与错向加深与翻正的分子。"""
    before = ((v0 - z) / 2) ** 2
    after = ((v - z) / 2) ** 2
    diff = after - before
    return dict(
        brier=after,
        delta_brier=diff,
        abs_dv=abs(v - v0),
        closer=diff < -1e-6,
        similar=abs(diff) <= 1e-6,
        farther=diff > 1e-6,
        signed_value=v,
        wrong_way=z * v0 < 0,
        amplified_value=z * v < z * v0 < 0,
        corrected_sign=z * v0 < 0 < z * v,
        lost_sign=z * v < 0 < z * v0,
    )


def action_change(row: Row, outcomes: dict[int, int]) -> Row:
    """候选必须包含原首选和搜索首选。比较终局收益与访问份额，二者含义分开。"""
    root, a = row["root_choice"], row["action"]
    s = row["search"]
    q = dict(zip(row["legal"], row["prior"], strict=True))
    v = {k: n / s["budget"] for k, n, *_ in s["visits"]}
    best = max(outcomes.values())
    missed = outcomes[root] < best
    delta = outcomes[a] - outcomes[root]
    return dict(
        improved=delta > 0,
        harmed=delta < 0,
        same_action=root == a,
        changed_tie=root != a and not delta,
        root_inferior=missed,
        search_inferior=outcomes[a] < best,
        gain=delta / 2,
        amplified_choice=missed and root == a and v.get(root, 0) > q[root],
        original_share_change=v.get(root, 0) - q[root],
        better_share_change=sum(v.get(k, 0) - q[k] for k, z in outcomes.items() if z > outcomes[root]),
    )


class Means:
    """为稀疏指标分别计数；布尔指标同时报告出现次数和比例，空组不填零。"""

    def __init__(self):
        self.n = Counter()
        self.total = Counter()
        self.examples = {}
        self.rows = 0

    def add(self, values: Row, key: str = "") -> None:
        """添加一个位置的有效指标。缺项不进入该指标分母。"""
        self.rows += 1
        for k, v in values.items():
            require(math.isfinite(v), f"{key} 非有限指标 {k}")
            self.n[k] += 1
            self.total[k] += v
            if key and v is True and k not in self.examples:
                self.examples[k] = key

    def result(self) -> Row:
        """按各自有效分母归约。"""
        return dict(
            rows=self.rows,
            n=dict(self.n),
            totals=dict(self.total),
            mean={k: v / self.n[k] for k, v in self.total.items()},
            examples=self.examples,
        )


def check_move(row: Row, method: Row, key: str) -> None:
    """校验合法先验、实走、预算、深度和价值视角；不靠浮点容差放过一次改选。"""
    legal, q = row["legal"], row["prior"]
    require(
        legal == sorted(set(legal))
        and legal
        and legal[0] >= 0
        and legal[-1] == 81
        and len(legal) == len(q)
        and min(q) >= 0
        and abs(sum(q) - 1) < 1e-6
        and abs(row["value"]) <= 1
        and row["root_encodings"] == 1
        and 0 <= row["illegal_mass"] <= 1
        and row["root_choice"] == legal[q.index(max(q))],
        f"{key} 合法先验或根首选不符",
    )
    if method["name"] == "A":
        require("search" not in row and row["action"] == row["root_choice"], f"{key} A 选着不符")
        return
    s, n = row["search"], method["budget"]
    votes = s["visits"]
    ids = [v[0] for v in votes]
    require(
        ids == sorted(set(ids))
        and set(ids) <= set(legal)
        and all(
            type(count) is int
            and count > 0
            and abs(qv) <= 1
            and abs(child) <= 1
            and (count > 1 and not term or abs(qv + child) < 1e-6)
            for _, count, qv, child, term in votes
        )
        and sum(v[1] for v in votes) == s["budget"] == n
        and abs(sum(v[1] * v[2] for v in votes) / n - s["value"]) < 1e-6
        and row["action"] == max(votes, key=lambda v: v[1])[0],
        f"{key} 根访问数、选着或 Q 不符",
    )
    backups, pred, terminals, suffixes = [s[k] for k in ("backups", "predicted", "terminals", "suffixes")]
    for hist in (backups, pred, terminals, suffixes):
        require(
            all(type(v) is int and v > 0 and str(int(k)) == k and int(k) >= 0 for k, v in hist.items()),
            f"{key} 深度直方图格式",
        )
    require(
        sum(backups.values()) == n
        and "0" not in backups
        and all(
            (not method["depth"] or int(d) <= method["depth"])
            and backups.get(d, 0) >= pred.get(d, 0) + terminals.get(d, 0)
            for d in backups.keys() | pred.keys() | terminals.keys()
        ),
        f"{key} 深度分母不符",
    )
    expected = Counter()
    for d, count in pred.items():
        expected[str(int(d) % method["segment"])] += count
    require(
        dict(expected) == suffixes
        and expected["0"] == s["reencoded"]
        and (not method["name"].startswith("B") or s["reencoded"] == 0),
        f"{key} 换段或后缀错误",
    )


def move_metrics(row: Row, z: int) -> Row:
    """计算每手统计，z 为落子方的实战结果。"""
    info = dict(
        passed=row["action"] == 81,
        fallback=row["fallback"],
        illegal_mass=row["illegal_mass"],
        root_brier=((row["value"] - z) / 2) ** 2,
        root_encodings=row["root_encodings"],
    )
    if "search" in row:
        s = row["search"]
        n = s["budget"]
        visits = {a: count / n for a, count, *_ in s["visits"]}
        info.update(value_change(row["value"], s["value"], z))
        info.update(
            changed=row["root_choice"] != row["action"],
            reencoded=s["reencoded"],
            backed=n,
            new_predictions=sum(s["predicted"].values()),
            new_terminals=sum(s["terminals"].values()),
            reached_five=any(int(k) >= 5 for k in s["predicted"]),
            max_prediction_depth=max(map(int, s["predicted"]), default=0),
            policy_tv=0.5 * sum(abs(p - visits.get(a, 0)) for a, p in zip(row["legal"], row["prior"])),
            visit_share=visits[row["action"]],
            prior_share=max(row["prior"]),
        )
    return info


def leaf_metrics(sample: Row, move: Row) -> Row:
    """在同一叶执子方视角比较搜索中原始预测与事后重新看盘。两者均不作为真值。"""
    ref, p, v = sample["reference"], sample["p"], sample["v"]
    legal = ref["legal"]
    path = sample["path"]
    require(
        legal == sorted(set(legal))
        and legal[-1] == 81
        and len(p) == 82
        and min(p) >= 0
        and abs(sum(p) - 1) < 1e-5
        and abs(v) <= 1
        and abs(ref["value"]) <= 1
        and ref["player"] == move["player"] * (-1) ** len(path)
        and path[0] in move["legal"]
        and len(legal) == len(ref["prior"])
        and abs(sum(ref["prior"]) - 1) < 1e-6,
        "树内叶预测或目标视角不符",
    )
    mass = sum(p[a] for a in legal)
    q = [p[a] / mass if mass else 1 / len(legal) for a in legal]
    best = legal[q.index(max(q))]
    return dict(
        changed=best != ref["root_choice"],
        tv=0.5 * sum(abs(a - b) for a, b in zip(q, ref["prior"])),
        abs_dv=abs(v - ref["value"]),
        opposite_sign=v * ref["value"] < 0,
        illegal_mass=sum(p) - mass,
        reference_illegal_mass=ref["illegal_mass"],
        top_prob_delta=max(q) - max(ref["prior"]),
        selected_branch=path[0] == move["action"],
    )


def prediction_metrics(row: Row) -> list[Row]:
    """从全 82 项 log_softmax 独立重算 CE。合法化仅用于首选和距离。"""
    z, legal = row["z"], row["legal"]
    require(
        z in (-1, 0, 1)
        and legal == sorted(set(legal))
        and legal[-1] == 81
        and legal[0] >= 0
        and row["action"] in legal,
        "诊断目标或合法集异常",
    )
    votes = dict(row["label"])
    require(
        len(votes) == len(row["label"])
        and set(votes) <= set(legal)
        and all(type(v) is int and v > 0 for v in votes.values()),
        "访问标签不合法",
    )
    n = sum(votes.values())
    if votes:
        teacher = min(votes, key=lambda a: (-votes[a], a))
    stats = []
    for i, pred in enumerate(row["predictions"]):
        logp, v = pred["log_p"], pred["v"]
        require(
            len(logp) == 82 and abs(v) <= 1 and all(math.isfinite(x) and x < 1e-6 for x in logp),
            "预测非有限或范围错误",
        )
        p = [math.exp(x) for x in logp]
        require(abs(sum(p) - 1) < 1e-5, "策略质量错误")
        mass = sum(p[a] for a in legal)
        q = {a: p[a] / mass if mass else 1 / len(legal) for a in legal}
        best = max(q, key=q.get)
        if not i:
            baseline, first, initial = q, best, v
        fields = dict(
            choice=best,
            played_prob=q[row["action"]],
            top_prob=q[best],
            illegal_mass=sum(p) - mass,
            changed=first != best,
            tv=0.5 * sum(abs(q[a] - baseline[a]) for a in legal),
            **value_change(initial, v, z),
        )
        if votes:
            fields.update(
                teacher=teacher,
                teacher_prob=q[teacher],
                agree=best == teacher,
                ce=-sum(count * logp[a] for a, count in votes.items()) / n,
                label_tv=0.5 * sum(abs(q[a] - votes.get(a, 0) / n) for a in legal),
            )
            fields["ce_gain"] = (stats[0]["ce"] - fields["ce"]) if i else 0.0
        stats.append(fields)
    return stats


def diagnostic_summary(rows, expected: dict, slow: int) -> Row:
    """按共同题目、执子方与盘内均值统计。检查漏题、重复、奇数深度视角和行分母。"""
    totals, per_game, seen = defaultdict(Means), defaultdict(Means), defaultdict(set)
    for row in rows:
        kind, gid, j = row["kind"], row["game"], row["ply"]
        spec = expected[kind, gid]
        key = f"{kind}/{gid}/{j}"
        require(
            j not in seen[kind, gid]
            and 0 <= j < spec["length"]
            and row["steps"] == spec["steps"]
            and row["z"] == spec["result"] * (1 if j % 2 == 0 else -1)
            and row["collector_step"] == spec["collector_step"]
            and row["collector_version"] == spec["collector_version"],
            f"{key} 题目身份或视角不符",
        )
        seen[kind, gid].add(j)
        old = kind == "old"
        require(
            (not old or row["label"])
            and (old or j >= 5)
            and (not row["label"] or sum(v[1] for v in row["label"]) == slow)
            and [p["depth"] for p in row["predictions"]] == ([0, 0] if old else list(range(6))),
            f"{key} 深度或标签错误",
        )
        values = prediction_metrics(row)
        require(agrees(values, row["metrics"]), f"{key} 分项误差与原始预测不符")
        for i, data in enumerate(values):
            name = f"{kind}/" + (("H" if i == 0 else "T") if old else str(i))
            measures = {k: v for k, v in data.items() if k not in ("choice", "teacher")}
            totals[name].add(measures, key)
            per_game[name, gid].add(measures)
            totals[name + ("/black" if j % 2 == 0 else "/white")].add(measures, key)
            if old and not values[0]["agree"]:
                totals[name + "/disagreement"].add(measures, key)
            if kind == "post":
                totals[name + f"/collector-{row['collector_step']}"].add(measures, key)
    for k, spec in expected.items():
        require(len(seen[k]) == spec["expected"], f"{k} 缺失诊断行")
    for (name, _), acc in per_game.items():
        totals[name + "/game"].add(acc.result()["mean"])
    return {name: acc.result() for name, acc in totals.items()}
