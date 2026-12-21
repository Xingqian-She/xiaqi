"""auto_v1 在开局前选定整轮策略，试算本身只在 C++ 真实根进行。"""

import math
import random
from copy import deepcopy
from dataclasses import asdict, dataclass

from .engine_client import Message

WINDOW = 16
AUTO_TURNS = 3
THRESHOLDS = (-0.90, -0.95, -0.98, -0.99)
COUNTS = ("wins", "draws", "losses", "turn_sum", "saved_moves")


def check_trial_turns(size: int, turns: int) -> None:
    """校准窗口仅比较同一回合数的试算，显式配置或生效值与 auto_v1 不符时抛 ValueError。"""
    if turns != AUTO_TURNS:
        raise ValueError(f"auto_v1 需要 board_size={size} 的 resign_turns={AUTO_TURNS}")


def check_trial_settings(settings: Message) -> None:
    """检查引擎生效的全部档位和各池连续回合数。与 auto_v1 校准条件不符时抛 ValueError。"""
    if tuple(settings["trial_thresholds"]) != THRESHOLDS:
        raise ValueError("auto_v1 与引擎认输试算档位不一致")
    for size, options in settings["by_size"].items():
        check_trial_turns(int(size), options["resign_turns"])


def safe_error_rate(errors: int, hits: int) -> bool:
    """单侧精确二项上限是否不超过 2%。四档共用 5% 显著性水平，零触发不通过。"""
    if not 0 <= errors <= hits:
        raise ValueError("误判计数越界")
    if errors * 50 >= hits:
        return False
    # 在边界 p=1/50 比较下尾 P(X<=errors) 与 0.05/4，等价于反解上置信限。
    # 从最大项向下累加相对质量，避免长窗口内起始概率下溢。
    log_last = (math.lgamma(hits + 1) - math.lgamma(errors + 1) - math.lgamma(hits - errors + 1)
                + errors * math.log(.02) + (hits - errors) * math.log(.98))
    term = total = 1.
    for k in range(errors, 0, -1):
        term *= 49 * k / (hits - k + 1)
        total += term
        if term < 1e-16:
            break
    return log_last + math.log(total) <= math.log(.05 / len(THRESHOLDS))


def merge_trials(previous: Message | None, part: Message) -> Message:
    """按同一整轮的配置合并独立请求报告，返回副本。档位或有效配置不一致时拒绝混合。"""
    result = deepcopy(part)
    if previous is None:
        return result
    if any(previous[name] != part[name] for name in ("enabled", "threshold", "turns")):
        raise ValueError("认输配置不符")
    for group in ("natural", "exempt"):
        current, old = result[group], previous[group]
        current["games"] += old["games"]
        for row, before in zip(current["rows"], old["rows"], strict=True):
            if row["threshold"] != before["threshold"]:
                raise ValueError("试算阈值不符")
            for key in COUNTS:
                row[key] += before[key]
    return result


def _candidates(history: list[Message]) -> list[Message]:
    rows = []
    for i, threshold in enumerate(THRESHOLDS):
        hits = errors = saved = 0
        for report in history:
            sample = report["exempt" if report["enabled"] else "natural"]
            row = sample["rows"][i]
            if row["threshold"] != threshold or report["turns"] != AUTO_TURNS:
                raise ValueError("不兼容的试算窗口")
            mistakes = row["wins"] + row["draws"]
            errors += mistakes
            hits += mistakes + row["losses"]
            saved += row["saved_moves"]
        # 触发根已经完成搜索，只有其后的手数可以节省。
        net = saved - hits
        passed = len(history) >= 4 and net >= 5 * hits and safe_error_rate(errors, hits)
        rows.append(dict(threshold=threshold, hits=hits, errors=errors, saved_searches=net, passed=passed))
    return rows


@dataclass(frozen=True)
class Decision:
    """数据库内每轮唯一的 auto_v1 决策。allowed 使用整轮开局序号，候选计数供复查。"""

    threshold: float | None
    allowed: list[int]
    candidates: list[Message]
    rounds: int

    def check_ending(self, opening: int, reason: str) -> None:
        """用整轮开局号核对真实认输。名单外认输抛 RuntimeError，禁止提交或计入试算。"""
        if reason == "resignation" and opening not in self.allowed:
            raise RuntimeError(f"发生名单外认输，整批开局号 {opening}")

    def request(self, missing: list[int], target: int) -> Message:
        """检查整轮额度并映射到本次有缺口的请求，禁止重抽。"""
        if (self.threshold is not None and self.threshold not in THRESHOLDS
                or self.allowed != sorted(set(self.allowed))
                or any(type(index) is not int or not 0 <= index < target for index in self.allowed)
                or len(self.allowed) > (target // 5 if self.threshold is not None else 0)):
            raise ValueError("数据库中的认输名单或阈值不合法")
        allowed = set(self.allowed)
        return dict(resign_threshold=self.threshold,
                    resign_allowed=[i for i, opening in enumerate(missing) if opening in allowed])

    def validate(self, report: Message, games: int, allowed: int, resigned: int) -> None:
        """与已确认提交的盘数、名单和真实终局核对，错误报告不得进入校准窗口。"""
        active = self.threshold is not None
        if (report["enabled"] != active or (active and report["threshold"] != self.threshold)
                or report["turns"] != AUTO_TURNS or report["natural"]["games"] != games - resigned
                or report["exempt"]["games"] != (games - allowed if active else 0)):
            raise ValueError("试算报告与实际认输策略或盘数不一致")
        for group in (report["natural"], report["exempt"]):
            for row, threshold in zip(group["rows"], THRESHOLDS, strict=True):
                hits = row["wins"] + row["draws"] + row["losses"]
                if (row["threshold"] != threshold or any(type(row[k]) is not int or row[k] < 0 for k in COUNTS)
                        or hits > group["games"] or row["saved_moves"] < hits):
                    raise ValueError("试算计数异常")

    def fields(self) -> Message:
        """返回可直接序列化的独立决策副本。"""
        return asdict(self)


def decide(history: list[Message], target: int, sampler: random.Random) -> Decision:
    """从新到旧传入最多 17 份已核对的整轮报告，比较相邻两个 16 轮窗口。

    开启或放宽需要的证据按档位检查。仅在允许真实认输时消耗专用随机源，与展示、搜索流隔离。
    """
    recent = history[:WINDOW]
    rows = _candidates(recent)
    previous = {row["threshold"] for row in _candidates(history[1:WINDOW+1]) if row["passed"]}
    current = recent[0]["threshold"] if recent and recent[0]["enabled"] else None
    eligible = [row for row in rows if row["passed"] and (
        row["threshold"] in previous or current is not None and row["threshold"] <= current
    )]
    if not eligible or target < 5:
        return Decision(None, [], rows, len(recent))
    best = max(eligible, key=lambda row: (row["saved_searches"], -row["threshold"]))
    return Decision(best["threshold"], sorted(sampler.sample(range(target), target // 5)), rows, len(recent))
