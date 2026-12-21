"""在独立实验的完整棋谱上评估最新快照。按落子前局面统计胜负预测误差。"""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from itertools import islice
from statistics import fmean

from .checkpoints import Snapshot, latest, load
from .database import open_database
from .engine_client import EngineClient, Message, open_engine, result
from .events import warn
from .experiment import LockedExperiment, game_rules, locked_experiment, read_config, validate_engine
from .replay import replay


def summarize(rows: list[Message]) -> Message:
    """按实走根等权，返回局面数和胜负 Brier 分数。和棋按半胜折算，空输入抛 ValueError。"""
    if not rows:
        raise ValueError("没有可评估的实走根")
    return {"roots": len(rows), "value_brier": fmean(((r["v"] - r["target"]) / 2) ** 2 for r in rows)}


@dataclass(frozen=True)
class Holdout:
    """在同一写锁内读取的来源、整盘记录和实走序列。actions 以留出库的 game_id 为键。"""

    source: Message
    records: list[Message]
    actions: dict[int, tuple[int, ...]]

    def select(self, ids: list[int]) -> "Holdout":
        """仅保留换色对弈实际选中的开局来源，未采用的候选不参与查重和规则比较。"""
        selected = set(ids)
        rows = [row for row in self.records if row["game_id"] in selected]
        rules = {str(g["board_size"]): game_rules(g) for g in rows}
        return Holdout(dict(self.source, rules=rules, game_ids=ids), rows, {i: self.actions[i] for i in ids})


async def holdout_games(name: str, games: int) -> Holdout:
    """按新到旧至多取 games 盘，按留出实验的生效规则核对并独立复盘。规则冲突或空库抛 ValueError。"""
    if games < 1:
        raise ValueError("盘数必须为正")
    with locked_experiment(name) as source:
        cfg = read_config(source.root, new=False)
        settings = await validate_engine(cfg)
        with open_database(source) as store:
            records = list(islice((g for page in store.pages(64) for g in page), games))
    if not records:
        raise ValueError("留出实验没有已提交棋谱")
    rules = {}
    for row in records:
        size = str(row["board_size"])
        if size not in settings["by_size"] or game_rules(row) != game_rules(settings["by_size"][size]):
            raise ValueError(f"留出棋谱 {row['game_id']} 与来源实验的规则不符")
        rules[size] = game_rules(row)
    actions = {g["game_id"]: tuple(m["id"] for m in g["moves"]) for g in replay(records)}
    info = dict(name=name, **cfg.identity, seed=settings["seed"], selfplay_seed=settings["selfplay_seed"],
                rules=rules, game_ids=list(actions))
    return Holdout(info, records, actions)


def _overlap(exp: LockedExperiment, snap: Snapshot, sample: Holdout) -> dict[int, int]:
    """按同尺寸、整盘实走相同查重。返回留出 ID 到实验库示例 ID，不推断是否实际抽样过。"""
    if snap.model_step == 0 and not (exp.root / "postgresql").exists():
        return {}  # 只搜索根的基准无棋谱库，也没有训练步。
    keys = {g["game_id"]: (g["board_size"], sample.actions[g["game_id"]]) for g in sample.records if g["move_count"]}
    targets = set(keys.values())
    wanted = {(n, len(actions)) for n, actions in targets}
    matches = {}
    with open_database(exp) as store:
        store.validate_progress(snap.game_id, snap.model_step)
        for page in store.pages(256):
            candidates = [g for g in page if (g["board_size"], g["move_count"]) in wanted]
            if not candidates:
                continue
            for g in replay(candidates):
                key = (g["board_size"], tuple(m["id"] for m in g["moves"]))
                if key in targets:
                    matches.setdefault(key, g["game_id"])
            if len(matches) == len(targets):
                break
    return {i: matches[key] for i, key in keys.items() if key in matches}


@asynccontextmanager
async def evaluation_engine(name: str, sample: Holdout, *, diagnostic: bool) -> AsyncIterator[tuple[EngineClient, Message]]:
    """锁内核对模型、规则和留出集，返回只读引擎与来源报告。诊断模式允许重叠及跨规则估值。

    重复实验身份始终拒绝。相同采棋种子提示风险。未声明尺寸可按棋谱自身规则做跨尺寸估值。
    """
    with locked_experiment(name) as exp:
        cfg = read_config(exp.root, new=False)
        if cfg.identity["experiment_id"] == sample.source["experiment_id"]:
            raise ValueError("模型与留出集的实验身份相同")
        snap = latest(exp.root, cfg)
        overlap = _overlap(exp, snap, sample)
        if overlap and not diagnostic:
            raise ValueError(f"留出集与 {name} 整盘重叠（留出 ID 到实验库 ID）{overlap}，仅可用 --diagnostic 诊断")
        async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
            await load(engine, exp.root, cfg, snap, collect=True)
            try:
                settings = result(await engine.request("status"))["settings"]
                rules = {n: game_rules(s) for n, s in settings["by_size"].items()}
                conflicts = [int(n) for n, r in sample.source["rules"].items() if n in rules and rules[n] != r]
                if conflicts and not diagnostic:
                    raise ValueError(f"{name} 与留出集规则不一致，board_size={conflicts}，仅可用 --diagnostic 诊断")
                same_seed = settings["selfplay_seed"] == sample.source["selfplay_seed"]
                if same_seed:
                    warn(f"{name} 与留出集的采棋种子相同，整盘查重不能证明独立性")
                yield engine, dict(name=name, **cfg.identity, step=snap.model_step, model_version=snap.model_version,
                                   snapshot_id=snap.snapshot_id, board_size=cfg.board_size, rules=rules,
                                   seed=settings["seed"], selfplay_seed=settings["selfplay_seed"],
                                   same_selfplay_seed=same_seed, overlap=overlap, rule_conflicts=conflicts)
            finally:
                result(await engine.request("save_and_quit"))


async def evaluate(name: str, holdout: str, games: int, *, diagnostic: bool = False) -> Message:
    """从另一实验按整盘逐根评估同一份快照。默认拒绝整盘重叠与同尺寸规则冲突，诊断显式标记。"""
    if name == holdout:
        raise ValueError("请使用独立留出实验")
    sample = await holdout_games(holdout, games)
    async with evaluation_engine(name, sample, diagnostic=diagnostic) as (engine, model):
        rows = []
        for game in sample.records:
            rows.extend(result(await engine.request("value_probe", game=game))["rows"])
        return dict(experiment=name, step=model["step"], snapshot_id=model["snapshot_id"], holdout=holdout,
                    mode="diagnostic" if diagnostic else "holdout", model=model, source=sample.source,
                    game_ids=sample.source["game_ids"], **summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("holdout")
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--diagnostic", action="store_true", help="允许重叠或规则不同的诊断，不作为独立评测")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(**vars(args))), allow_nan=False, indent=2))
