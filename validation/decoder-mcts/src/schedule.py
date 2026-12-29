"""在推理前一次性确定选手、开局、颜色和赛程。"""

from .files import Row, require

BUDGETS = (8, 16, 32, 64, 100, 200, 400, 600, 1200)


def method(name: str, step: int, budget: int = 600) -> Row:
    """A 不搜索。B 的段长为 6，避免五手内换根。C 的 0 深度代表不设上限。"""
    if name == "A":
        return dict(name=name, step=step, depth=0, segment=0, budget=0)
    modes = {**{f"B{i}": (i, 6) for i in range(1, 6)}, "C": (0, 5), "D": (5, 1), "E": (5, 5)}
    depth, segment = modes[name]
    return dict(name=name, step=step, depth=depth, segment=segment, budget=budget)


def schedule(source: Row, suite: str) -> list[Row]:
    """使用同一开局列表的前 n 对。主赛中已下过的组合不重复下。"""
    t, p = source["T"], source["P"]
    slow = source["effective"]["slow"]
    matches = []

    def add(
        label: str, left: str, right: str, a: int = t, b: int = t, budget: int = slow, primary: bool = False
    ) -> None:
        matches.append(
            dict(
                id=label,
                left=method(left, a, budget),
                right=method(right, b, slow),
                pairs=source["pairs" if primary else "extension_pairs"],
            )
        )

    add("main", "B5", "A", primary=True)
    if p is not None:
        add("student", "A", "A", t, p, primary=True)
    if suite == "full":
        for n in BUDGETS:
            if n != slow:
                add(f"budget-{n}", "B5", "A", budget=n)
        for d in range(1, 5):
            add(f"depth-{d}", f"B{d}", "A")
        for left, right in (("B5", "B1"), ("C", "A"), ("C", "B5"), ("E", "B5"), ("C", "E"), ("D", "B5")):
            add(f"{left}-{right}", left, right)
        points = source["milestones"]
        for early, late in zip(points, points[1:]):
            add(f"gain-{early}", "B5", "A", early, early)
            if late != t:
                add(f"student-{late}", "A", "A", late, early)
            add(f"catch-{late}", "A", "B5", late, early)
            add(f"search-{late}", "C", "C", late, early)
    require(len({m["id"] for m in matches}) == len(matches), "重复对战")
    return matches
