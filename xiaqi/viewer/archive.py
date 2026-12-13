"""轮次快照的生产、发布和只读访问。仅实验写锁持有者发布。"""

import asyncio
import json
import os
import re
import subprocess
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..engine_client import DEFAULT_ENGINE, Message
from ..events import warn

KEEP_ROUNDS = 5
ROUND_ID = re.compile(r"[0-9a-f]{32}-[1-9][0-9]*")


def display_count(requested: int | None, games_per_round: int) -> int:
    """返回完整轮抽样数，默认至多 8 盘，0 关闭。显式值非法时在开库前抛 ValueError。"""
    if requested is None:
        return min(8, games_per_round - 1)
    if type(requested) is not int or not 0 <= requested < games_per_round:
        raise ValueError("--show-games 须为 0 或严格小于 games_per_round 的正整数")
    return requested


def replay(games: list[Message]) -> list[Message]:
    """调用无模型的 C++ 复盘程序，同序返回每盘 T+1 帧、执子方及 T 个动作，失败抛异常。"""
    engine = Path(os.environ.get("XIAQI_ENGINE", DEFAULT_ENGINE))
    binary = os.environ.get("XIAQI_REPLAY", str(engine.with_name("xiaqi_replay")))
    result = subprocess.run([binary], input=json.dumps(games, allow_nan=False), capture_output=True,
                            text=True, encoding="utf-8", timeout=30, start_new_session=True)
    if result.returncode:
        raise ValueError(f"展示复盘失败 {result.stderr.strip()}")
    return json.loads(result.stdout)


def _game(row: Message, review: Message, frames: Message) -> Message:
    moves, turns = frames["moves"], review["turns"]
    if (row["game_id"] != frames["game_id"] or len(moves) != row["move_count"]
            or len(turns) != len(moves) + int(row["end_reason"] == "resignation")):
        raise ValueError("棋谱与诊断手数或 ID 不一致")
    for i, turn in enumerate(turns):
        action = turn["action"]
        if i == len(moves):
            if action is not None:
                raise ValueError("认输回合不应有实走")
            continue
        move = moves[i]
        if (not action or move["id"] != action["id"] or move["selected"] != action["count"]
                or move["total"] != turn["root"]["count"]):
            raise ValueError(f"第 {i+1} 手的落点或访问次数与棋谱不符")
        action["vertex"] = move["vertex"]
    meta = {key: row[key] for key in ("game_id", "move_count", "black_result", "end_reason", "board_size", "komi")}
    return {**meta, **review, "columns": frames["columns"], "black_margin": frames["black_margin"], "boards": frames["boards"],
            "players": frames["players"]}


@dataclass(frozen=True)
class RoundSnapshot:
    """一轮已核实的完局。生产者独占 reviews，发布后页面只读取 JSON，不借用引擎或数据库。"""

    meta: Message
    reviews: list[tuple[Message, Message]]
    selected: list[int]

    def build(self) -> tuple[Message, list[Message]]:
        """校验抽样序号、复盘并核对实走，返回索引项与详细对局。失败时不改变已发布轮次。"""
        pairs = sorted(self.reviews, key=lambda pair: pair[1]["index"])
        if [review["index"] for _, review in pairs] != self.selected:
            raise ValueError("收到的诊断与抽样名单不一致")
        frames = replay([game for game, _ in pairs])
        games = [_game(game, review, frame) for (game, review), frame in zip(pairs, frames, strict=True)]
        keys = ("game_id", "move_count", "black_result", "black_margin", "end_reason", "exempt")
        return {**self.meta, "games": [{k: g[k] for k in keys} for g in games]}, games


def _replace(path: Path, data: object) -> None:
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".pending-", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Archive:
    """root 为单个实验目录。只读方法不取锁、不建目录。publish 仅限持实验写锁的串行调用方。"""

    def __init__(self, root: Path) -> None:
        self.folder = root / "viewer"
        self.index = self.folder / "index.json"
        self.history = root / "resignation.jsonl"

    def rounds(self) -> list[Message]:
        """按新到旧返回已发布索引。首次发布前为空。"""
        try:
            return json.loads(self.index.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []

    def game(self, round_id: str, game_id: int) -> Message:
        """只读取当前索引中的一盘。轮次过期、标识非法或盘不存在均抛 KeyError。"""
        if not ROUND_ID.fullmatch(round_id) or not any(r["round_id"] == round_id for r in self.rounds()):
            raise KeyError(round_id)
        try:
            games = json.loads((self.folder / f"{round_id}.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise KeyError(round_id) from exc
        for game in games:
            if game["game_id"] == game_id:
                return game
        raise KeyError(game_id)

    def summaries(self) -> list[Message]:
        """按新到旧读取长期试算结果，忽略正在追加或意外中断留下的残行。"""
        if not self.history.exists():
            return []
        rows = []
        with self.history.open("rb") as stream:
            for line in stream:
                try:
                    rows.append(json.loads(line))
                except (UnicodeError, json.JSONDecodeError):
                    continue
        return rows[::-1]

    def publish(self, snapshot: RoundSnapshot) -> None:
        """原子替换整轮详情与索引，成功后回收最近五轮以外的详情。空抽样只写汇总。"""
        key = snapshot.meta["round_id"]
        if not ROUND_ID.fullmatch(key):
            raise ValueError("轮次标识无效")
        with self.history.open("ab+") as f:
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write((json.dumps(snapshot.meta, ensure_ascii=False, allow_nan=False) + "\n").encode())
        if not snapshot.selected:
            return
        item, games = snapshot.build()
        self.folder.mkdir(exist_ok=True)
        rounds = [item, *self.rounds()[:KEEP_ROUNDS-1]]
        _replace(self.folder / f"{key}.json", games)
        _replace(self.index, rounds)
        keep = {r["round_id"] for r in rounds}
        for path in self.folder.iterdir():
            if (path.name.startswith(".pending-") or
                    (path.suffix == ".json" and ROUND_ID.fullmatch(path.stem) and path.stem not in keep)):
                path.unlink(missing_ok=True)


class RoundPublisher:
    """实验内单写入者。只在提交核对成功后入队，至多一轮在后台复盘，不占用训练引擎。"""

    def __init__(self, root: Path, run_id: str, search: Message) -> None:
        self.archive = Archive(root)
        self.run_id = run_id
        self.search = search
        self.pending: asyncio.Task | None = None
        self.status = "未启用"

    async def submit(self, number: int, step: int, result: Message, selected: list[int],
                     reviews: list[tuple[Message, Message]], checkpoint: Path | None, *,
                     target: int, mixed: bool) -> None:
        """转移本轮诊断的所有权。等待上一轮发布，随后让本轮与下一项训练或采棋并行。"""
        await self.drain()
        meta = {"version": 2, "model_version":result["model_version"], "round_id": f"{self.run_id}-{number}", "run_id": self.run_id,
                "round": number, "model_step": step, "checkpoint": str(checkpoint) if checkpoint else None,
                "time": datetime.now(timezone.utc).isoformat(), "collected": result["completed_games"],
                "resignation": deepcopy(result.get("resignation")), "budget_mode": self.search.get("budget_mode", "fixed"),
                "slow_budget": self.search.get("slow_budget", 400)}
        snapshot = RoundSnapshot(meta, reviews, selected)
        if mixed or result["completed_games"] == target:
            self.pending = asyncio.create_task(asyncio.to_thread(self._publish_part,snapshot,target))

    def _publish_part(self, snapshot: RoundSnapshot, target: int) -> None:
        # 仅展示需要此文件。缺失时跳过不完整轮次，绝不拿它推进训练。
        self.archive.folder.mkdir(exist_ok=True)
        meta = snapshot.meta
        version = meta["model_version"]
        path = self.archive.folder / f'.partial-{version}-{meta["round"]}.json'
        if path.exists():
            old = json.loads(path.read_bytes())
            snapshot.reviews.extend(old["reviews"])
            meta["collected"] += old["collected"]
            for group in ("natural","exempt"):
                current = meta["resignation"][group]
                previous = old["resignation"][group]
                current["games"] += previous["games"]
                for a,b in zip(current["rows"],previous["rows"],strict=True):
                    if a["threshold"] != b["threshold"]:
                        raise ValueError("试算阈值不符")
                    for key in ("wins","draws","losses","turn_sum","saved_moves"):
                        a[key] += b[key]
        if meta["collected"] < target:
            _replace(path,{"collected":meta["collected"],"reviews":snapshot.reviews,
                           "resignation":meta["resignation"]})
            return
        if meta["collected"] != target:
            raise ValueError("复盘片段盘数不一致")
        self.archive.publish(snapshot)
        path.unlink(missing_ok=True)

    async def drain(self) -> None:
        """等待发布完成。展示错误写 stderr，不改变提交、训练和退出回执。"""
        if self.pending:
            try:
                await asyncio.wait_for(self.pending,timeout=35)
                if self.status != "降级":
                    self.status = "已排空"
            except Exception as exc:
                self.status = "降级"
                warn(f"复盘发布失败，采棋和训练继续。{exc}")
            self.pending = None
