"""搜索探测和自博弈回执的核对，供在线测速与离线日志共用。"""

from .client import EngineClient, Message, result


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


async def probe_roots(engine: EngineClient, prefixes: list[list[int]]) -> Message:
    """各合法历史只搜索一个真实根，返回计数，不消耗正式采棋种子或交付棋谱。

    引擎须空闲，历史从空盘起算且未终局。引擎拒绝请求时抛 RuntimeError。
    """
    report = result(await engine.request("search_probe", prefixes=prefixes))
    check_cache(report)
    backups = report["probe_backups"]
    if len(backups) != len(prefixes) or min(backups) < 1 or sum(backups) != report["root_backups"]:
        raise RuntimeError("固定局面逐根回传数与总数不符")
    return report
