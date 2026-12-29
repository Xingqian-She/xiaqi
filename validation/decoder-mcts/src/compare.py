"""按稳定键复核原始记录。只读比较不启动容器、数据库或模型。"""

import hashlib
import math
from collections import Counter
from pathlib import Path

from .files import Row, encode, read, require, verify_files
from .metrics import agrees
from .report import KEYS, ordered, row_key, summarize


def verified(root: Path) -> tuple[Row, Row]:
    """只承认已结束且原始记录可重新归约的结果。"""
    m = read(root / "manifest.json")
    require(
        hashlib.sha256((encode(m["source"]) + "\n").encode()).hexdigest() == m["input_hash"],
        "结果中的冻结清单已被修改",
    )
    require(m["state"] == "complete", f"{root.name} 尚未完成")
    require(set(m["done"]) == set(m["tasks"]), f"{root.name} 任务不全")
    require(
        {f"{k}.jsonl" for k in KEYS} | {"summary.json", "report.md", "comparison.md", "code.zip"}
        <= m["files"].keys(),
        "结果文件清单不完整",
    )
    verify_files(root, m["files"])
    require(m["files"]["openings.jsonl"] == m["source"]["files"]["openings.jsonl"], "开局摘要不一致")
    summary = summarize(root, m)
    require(agrees(summary, read(root / "summary.json")), f"{root.name} 汇总与原始记录不一致")
    return m, summary


def comparable(a: Row, b: Row) -> bool:
    """不把设备、实现或计时差异当成不同研究任务。"""
    return all(
        a[k] == b[k] for k in ("protocol", "input_hash", "suite", "branches", "matches", "questions", "statistics")
    )


class Diff:
    """逐项区分离散行为与有限数值。记录首个分歧处的原始数据。"""

    def __init__(self):
        self.counts = Counter()
        self.max_error = 0.0
        self.first = {}
        self.example = None
        self.key = ""

    def mark(self, field: str, x, y, category: str) -> None:
        self.counts[category] += 1
        self.first.setdefault(category, f"{self.key} {field}，{str(x)[:160]} / {str(y)[:160]}")

    def visit(self, x, y, path: str = "") -> None:
        """按字段比对，整数、标签、动作、实算净目必须完全一致。"""
        if x == y:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(x.keys() | y.keys()):
                if key not in x or key not in y:
                    self.mark(path + "." + key, x.get(key), y.get(key), "exact")
                else:
                    self.visit(x[key], y[key], path + "." + key)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                self.mark(path + ".length", len(x), len(y), "exact")
            for i, (a, b) in enumerate(zip(x, y)):
                self.visit(a, b, f"{path}[{i}]")
        elif isinstance(x, float) and isinstance(y, float) and not path.endswith("black_margin"):
            require(math.isfinite(x) and math.isfinite(y), "比较遇到非有限值")
            err = abs(x - y)
            self.max_error = max(err, self.max_error)
            if err > 1e-6 + 1e-5 * max(abs(x), abs(y)):
                self.mark(path, x, y, "numeric")
        else:
            self.mark(path, x, y, "exact")


def difference(left: Path, right: Path, a: Row, b: Row, sa: Row, sb: Row) -> str:
    """双方已各自复核。动作分叉后不再将不同局面当成同一输入比较。"""
    out = [
        f"## {left.name} 与 {right.name}",
        "",
        f"代码摘要相同 {a['code_hash'] == b['code_hash']}，环境相同 {a['environment'] == b['environment']}，"
        f"合批 {a['batch']} / {b['batch']}，任务耗时 {a['seconds']:.2f} / {b['seconds']:.2f} 秒。",
    ]
    if not comparable(a, b):
        keys = [
            k
            for k in ("protocol", "input_hash", "suite", "branches", "matches", "questions", "statistics")
            if a[k] != b[k]
        ]
        out.append("整次运行条件不同，无法判定整次复现。差异项为 " + ", ".join(keys) + "。")
        if any(k in keys for k in ("input_hash", "protocol", "statistics", "questions")):
            return "\n".join(out)
        out.append("仅比较两次共有的对战和诊断，不合并样本。")
    common = set(sa["matches"]) & set(sb["matches"])
    diff = Diff()
    games = {g["id"]: g for g in ordered(left, "games") if g["match"] in common}
    fork = {}
    for kind in ("moves", "games", "diagnostics", "branches", "openings"):
        if kind == "branches" and not (a["branches"] and b["branches"]):
            continue

        def selected(root):
            for row in ordered(root, kind):
                if kind == "moves" and row["game"] not in games:
                    continue
                if kind == "games" and row["id"] not in games:
                    continue
                if (
                    kind in ("moves", "diagnostics", "branches")
                    and row["game"] in fork
                    and (kind == "moves" or row["ply"] > fork[row["game"]])
                ):
                    continue
                yield row

        lhs, rhs = iter(selected(left)), iter(selected(right))
        x, y = next(lhs, None), next(rhs, None)
        while x is not None or y is not None:
            kx = row_key(kind, x) if x is not None else None
            ky = row_key(kind, y) if y is not None else None
            diff.key = f"{kind} {kx if kx is not None else ky}"
            if kx != ky:
                diff.mark("缺项", kx, ky, "exact")
                if ky is None or kx is not None and kx < ky:
                    x = next(lhs, None)
                else:
                    y = next(rhs, None)
                continue
            if kind == "moves" and x["action"] != y["action"]:
                fork[x["game"]] = x["ply"]
            if kind == "diagnostics" and x["game"] in fork:
                # 续弈改变后终局标签也可能改变。只比较分叉前的预测。
                x, y = ({"predictions": row["predictions"]} for row in (x, y))
            diff.visit(x, y)
            if not diff.example and diff.first and kind == "moves":
                diff.example = encode(dict(prefix=games[x["game"]]["actions"][: x["ply"]], left=x, right=y))
            x, y = next(lhs, None), next(rhs, None)
    same = all(sa["matches"][k]["verdict"] == sb["matches"][k]["verdict"] for k in common)
    out.extend(
        [
            f"精确字段差异 {diff.counts['exact']} 项，动作分叉 {len(fork)} 盘。"
            f"浮点超差 {diff.counts['numeric']} 项，最大绝对差 {diff.max_error:.8g}。",
            f"共有对战的统计判断同向 {same}。复跑不会增加独立样本数。",
        ]
    )
    for category, first in diff.first.items():
        out.append(f"首个 {category} 差异在 {first}。")
    if diff.example:
        out.extend(["", "首个逐手差异的前缀与记录", "", "```json", diff.example, "```"])
    return "\n".join(out)


def compare(left: Path, right: Path) -> str:
    """指定比较。摘要或完整性失败时先指出损坏，避免发布虚假的一致结论。"""
    a, sa = verified(left)
    b, sb = verified(right)
    return difference(left, right, a, b, sa, sb)
