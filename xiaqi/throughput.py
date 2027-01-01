"""只读分析 new / resume 的事件日志。逐次报告连续采棋和相邻完整计划轮次的耗时。"""

import argparse
import json
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

from .engine_client import Message


def check_cache(result: Message) -> None:
    """核对完整请求已执行的编码行、读出次数、动力学组数及固定池净字节。"""
    cache = result["encoder_cache"]
    if (result["forwards"]["encoder"]["samples"] != cache["requests"] - cache["hits"]
            or cache["peak_bytes"] > cache["limit_bytes"]):
        raise RuntimeError("Encoder 前向行数或缓存字节计数不符")
    fixed = cache["fixed"]
    branch = fixed["actual"] == "branch_a"
    if (sum(fixed[key] for key in ("self_kv_bytes", "z_bytes", "root_kv_bytes")) != result["cache_bytes"]
            or bool(fixed["fallback_reason"]) != (fixed["requested"] != fixed["actual"])):
        raise RuntimeError("推理缓存实际模式或字节计数不符")
    detail = result["inference"]
    boards = result["prepared_roots"] + sum(detail["new_leaves"].values())
    groups = sum((int(depth) + 1) * count for depth, count in detail["local_depths"].items())
    if (boards != result["forwards"]["prediction"]["samples"] or boards != sum(detail["local_depths"].values())
            or detail["dynamics_groups"] != (boards if branch else groups)):
        raise RuntimeError("预测棋盘或动力学有效组计数不符")
    if "graph" in result:
        graph = result["graph"]
        encoded = graph.get("encoder_rows", 0)
        roots = graph.get("root_rows", 0)
        segments = graph.get("segment_prefix_rows", 0)
        active = any((graph["batches"], encoded, roots, segments))
        if (graph["rows"] > detail["root_reuses"] or graph["batches"] > detail["slot_gathers"]
                or encoded > result["forwards"]["encoder"]["samples"]
                or roots > result["forwards"]["decoder_root"]["samples"]
                or segments + detail["root_reuses"] > result["forwards"]["decoder_prefix"]["samples"]
                or (active and (not result["cuda_graphs"] or fixed["actual"] == "full_prefix" or graph["fallback_reason"]))):
            raise RuntimeError("图重放与根投影复用计数不符")


def _elapsed(start: Message, end: Message) -> Message:
    wall = (datetime.fromisoformat(end["time"]) - datetime.fromisoformat(start["time"])).total_seconds()
    seconds = end["monotonic"] - start["monotonic"]
    if seconds < 0:
        raise ValueError("单调计时倒退，无法判断区间耗时")
    return dict(seconds=seconds, wall_seconds=wall, clock_delta_seconds=seconds - wall)


def _collection(request: Message, commits: list[Message], reply: Message | None, receipt: Message, target: int) -> Message:
    n = request["games"]
    measured = dict(kind="collection", request_id=request["request_id"], board_size=request["board_size"],
                    collection_id=request["collection_id"], requested=n, committed=receipt["committed"],
                    seconds=receipt["seconds"], wall_seconds=receipt.get("wall_seconds"),
                    clock_delta_seconds=receipt.get("clock_delta_seconds"))
    complete = (reply and reply["ok"] and not request["partial_round"] and not receipt["errors"] and n == target
                and all(receipt.get(key) == n for key in ("started_games", "completed_games", "received", "committed"))
                and len(commits) == len({e["game_id"] for e in commits}) == n
                and sorted(e["opening"] for e in commits) == list(range(n))
                and request["board_size"] == receipt["board_size"]
                and all(e["collection_id"] == request["collection_id"] and
                        all(e[k] == receipt[k] for k in ("board_size", "model_step", "model_version")) for e in commits))
    if not complete:
        return dict(**measured, status="incomplete_or_other_size")
    check_cache(receipt)
    moves = sum(row["move_count"] for row in commits)
    fast, slow = receipt["fast_moves"], receipt["slow_moves"]
    if receipt["budget_mode"] not in ("mixed", "fixed") or receipt["seconds"] <= 0:
        raise ValueError(f'{request["request_id"]} 搜索模式或计时无效')
    mixed = receipt["budget_mode"] == "mixed"
    if mixed and fast + slow != moves:
        raise ValueError(f'{request["request_id"]} 快慢搜手数与实走不一致')
    expected = fast * receipt["fast_budget"] + slow * receipt["slow_budget"] if mixed else moves * receipt["fixed_budget"]
    if expected != receipt["simulations"] or sum(receipt["backup_depths"]) != receipt["root_backups"]:
        raise ValueError(f'{request["request_id"]} 预算或回传次数不一致')
    # 认输的最后一次搜索不产生实走，仍须完整计入回传数。
    resignations = sum(e["end_reason"] == "resignation" for e in commits)
    extra = receipt["root_backups"] - expected
    if mixed:
        possible = {k * receipt["slow_budget"] + (resignations - k) * receipt["fast_budget"]
                    for k in range(resignations + 1)}
    else:
        possible = {resignations * receipt["fixed_budget"]}
    if extra not in possible or receipt["prepared_roots"] != moves + resignations:
        raise ValueError(f'{request["request_id"]} 实走、认输与根回传数不一致')
    # 固定预算的策略门槛为 1。混合预算的门槛为慢搜次数，只统计实际下出的手。
    qualified = slow if mixed else moves
    seconds = receipt["seconds"]
    cache = receipt["encoder_cache"]["fixed"]
    graph = receipt.get("graph", {})
    fallback = cache["fallback_reason"] or graph.get("fallback_reason")
    return dict(**measured, status="fallback" if fallback else "complete", model_step=receipt["model_step"],
                model_version=receipt["model_version"], budget_mode=receipt["budget_mode"],
                slots=receipt["encoder_cache"]["slots"], profile_search="search_cpu_ms" in receipt,
                resignations=resignations, moves_per_game=moves / n,
                moves=moves, fast_moves=fast, slow_moves=slow, qualified_moves=qualified, root_backups=receipt["root_backups"],
                backups_per_move=expected / moves if moves else None,
                moves_per_second=moves / seconds, qualified_per_second=qualified / seconds,
                backups_per_second=receipt["root_backups"] / seconds,
                last_four_seconds=_elapsed(commits[-5], receipt)["seconds"] if n > 4 else seconds,
                last_one_seconds=_elapsed(commits[-2], receipt)["seconds"] if n > 1 else seconds,
                drain_seconds=_elapsed(reply, receipt)["seconds"],
                board_impl=receipt["board_impl"], mcts_selection=receipt["mcts_selection"],
                requested_cache=cache["requested"], actual_cache=cache["actual"], fallback_reason=fallback,
                cuda_graphs=receipt.get("cuda_graphs", False), graph=graph, peak_allocated_bytes=receipt.get("peak_allocated_bytes"),
                peak_reserved_bytes=receipt.get("peak_reserved_bytes"))


def measurements(events: Iterable[Message]) -> Iterator[Message]:
    """按日志顺序产出单次采棋、首次更新和连续完整计划轮次的计时，不跨进程相减。

    读取带 monotonic 的 new / resume 日志。训练首步从本次启动计，完整一轮从上次计划末步计。
    非标准盘数、补缺、交付不全和显存回退单列，涉及它们的轮次也有标记。
    缺少单调时钟的旧运行标为 unavailable。采棋计数矛盾或新日志不完整时拒绝给出相应成绩。
    """
    start = request = previous = reply = None
    commits: list[Message] = []
    first = True
    statuses: list[str] = []
    save_requests = exports = 0
    for row in events:
        kind = row["kind"]
        if kind == "start":
            start, request, previous, reply = row, None, None, None
            first = True
            statuses = []
            save_requests = exports = 0
            if "monotonic" not in start:
                yield dict(kind="unavailable", run_id=start["run_id"], reason="missing_monotonic")
            continue
        if not start or row["run_id"] != start["run_id"]:
            raise ValueError("找不到本次运行的 start 事件")
        if "monotonic" not in start:
            continue
        if "monotonic" not in row:
            raise ValueError("日志缺少单调时间，不能用系统时间替代")
        if kind == "send":
            if row["command"] == "selfplay":
                if request:
                    raise ValueError("上次采棋缺少交付记录")
                request, commits, reply = row, [], None
            elif row["command"] == "save":
                save_requests += 1
            elif row["command"] == "export_weights":
                exports += 1
        elif kind == "receive" and request and row["request_id"] == request["request_id"] and "ok" in row:
            reply = row
        elif kind in ("committed", "collection"):
            if not request or request["request_id"] != row["request_id"]:
                raise ValueError("采棋事件与请求不匹配")
            if kind == "committed":
                commits.append(row)
                continue
            report = _collection(request, commits, reply, row, start["config"]["games_per_task"])
            statuses.append(report["status"])
            yield dict(run_id=start["run_id"], **report)
            request = None
        elif kind == "plan_update":
            if first:
                yield dict(kind="first_update", run_id=start["run_id"], model_step=row["model_step"],
                           new=start["new"], **_elapsed(start, row))
                first = False
            if not row["advance"]:
                continue
            stages = start["config"]["plan"]["stages"]
            steps = sum(stage.get("steps", 0) for stage in stages)
            if row["plan_steps"] % steps == 0:
                if previous and row["cycle"] == previous["cycle"] + 1:
                    yield dict(kind="cycle", run_id=start["run_id"], cycle=row["cycle"], collections=statuses,
                               save_requests=save_requests, export_requests=exports,
                               updates=row["model_step"] - previous["model_step"], **_elapsed(previous, row))
                previous, statuses = row, []
                save_requests = exports = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    with args.events.open(encoding="utf-8") as stream:
        for result in measurements(json.loads(line) for line in stream):
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
