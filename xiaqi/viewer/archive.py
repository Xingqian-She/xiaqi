"""批次快照的生产、发布和只读访问。仅实验写锁持有者发布。"""

import asyncio
import json
import os
import re
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..engine.client import Message
from ..events import warn
from ..engine.replay import replay
from ..resignation import merge_trials

KEEP_ROUNDS = 5
PUBLISH_WARNING_SECONDS = 35
ROUND_ID = re.compile(r"[0-9a-f]{32}-[1-9][0-9]*")


def display_count(requested: int | None, games_per_task: int) -> int:
    """返回整批抽样数，默认至多 8 盘，0 关闭。显式值非法时在开库前抛 ValueError。"""
    if requested is None:
        return min(8, games_per_task - 1)
    if type(requested) is not int or not 0 <= requested < games_per_task:
        raise ValueError("--show-games 须为 0 或严格小于 games_per_task 的正整数")
    return requested


def _game(row: Message, review: Message, frames: Message) -> Message:
    moves, turns = frames["moves"], review["turns"]
    if row["board_size"] != frames["board_size"]:
        raise ValueError("棋谱与复盘的 board_size 不一致")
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
    """一批已核实的完局。生产者独占 reviews，发布后页面只读取 JSON，不借用引擎或数据库。"""

    meta: Message
    reviews: list[tuple[Message, Message]]
    selected: list[int]

    def build(self) -> tuple[Message, list[Message]]:
        """校验抽样序号、复盘并核对棋盘尺寸和实走，返回索引项与详细对局。失败时不改变已发布批次。"""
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
        """只读取当前索引中的一盘。批次过期、标识非法或盘不存在均抛 KeyError。"""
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
        """原子替换整批详情与索引，成功后回收最近五批以外的详情。空抽样只写汇总。"""
        key = snapshot.meta["round_id"]
        if not ROUND_ID.fullmatch(key):
            raise ValueError("批次标识无效")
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
    """同一事件循环串行调用。至多一批在后台复盘，释放实验写锁前必须等待 drain。"""

    def __init__(self, root: Path, run_id: str) -> None:
        self.archive = Archive(root)
        self.run_id = run_id
        self.pending: asyncio.Task | None = None
        self.status = "未启用"

    async def submit(self, number: int, step: int, result: Message, selected: list[int],
                     reviews: list[tuple[Message, Message]], checkpoint: Path | None, *,
                     target: int, mixed: bool, budget_mode: str) -> None:
        """传入本次尺寸的实际搜索模式，转移本批诊断的所有权。等待上一批发布，随后让本批与下一项训练或采棋并行。"""
        await self.drain()
        meta = {"version": 2, "model_version":result["model_version"], "round_id": f"{self.run_id}-{number}", "run_id": self.run_id,
                "round": number, "model_step": step, "checkpoint": str(checkpoint) if checkpoint else None,
                "time": datetime.now(timezone.utc).isoformat(), "collected": result["completed_games"],
                "resignation": deepcopy(result.get("resignation")), "budget_mode": budget_mode, "board_size": result["board_size"],
                "slow_budget": result["slow_budget"]}
        snapshot = RoundSnapshot(meta, reviews, selected)
        if mixed or result["completed_games"] == target:
            self.pending = asyncio.create_task(asyncio.to_thread(self._publish_part,snapshot,target))

    def _publish_part(self, snapshot: RoundSnapshot, target: int) -> None:
        # 仅展示需要此文件。缺失时跳过不完整批次，绝不拿它推进训练。
        self.archive.folder.mkdir(exist_ok=True)
        meta = snapshot.meta
        version = meta["model_version"]
        path = self.archive.folder / f'.partial-{version}-{meta["round"]}.json'
        if path.exists():
            old = json.loads(path.read_bytes())
            snapshot.reviews.extend(old["reviews"])
            meta["collected"] += old["collected"]
            meta["resignation"] = merge_trials(old["resignation"], meta["resignation"])
        if meta["collected"] < target:
            _replace(path,{"collected":meta["collected"],"reviews":snapshot.reviews,
                           "resignation":meta["resignation"]})
            return
        if meta["collected"] != target:
            raise ValueError("复盘片段盘数不一致")
        self.archive.publish(snapshot)
        path.unlink(missing_ok=True)

    async def drain(self) -> None:
        """等待实际写入线程结束。超时仅告警，展示失败不改变业务回执，调用方取消时先排空再传播。"""
        task = self.pending
        if task is None:
            return
        try:
            # 取消 to_thread 的等待者不能停止线程。告警后仍须等它交还目录写权。
            _, running = await asyncio.wait([task], timeout=PUBLISH_WARNING_SECONDS)
            if running:
                self.status = "降级"
                warn("复盘发布耗时过长，等待本批写入完成")
            await asyncio.shield(task)
            if self.status != "降级":
                self.status = "已排空"
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
        except Exception as exc:
            self.status = "降级"
            warn(f"复盘发布失败，采棋和训练继续。{exc}")
        finally:
            self.pending = None
