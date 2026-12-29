"""配对实战、同根候选续弈和逐深度观测。结果均以真实执子方或指定左方为准。"""

from .files import Probe, Row, require
from .schedule import method


def game_id(match: str, opening: int, color: int) -> str:
    """左方执黑为 +1，执白为 -1。"""
    return f"{match}/{opening:04d}/{'B' if color == 1 else 'W'}"


def audit(probe: Probe, game: Row, moves: list[Row]) -> None:
    """从空盘重放全部着法，独立取得合法集与终局。额外保存临近硬上限的穷举结果。"""
    trace = probe("trace", actions=game["actions"], first=game["first"])
    require(all(game[k] == v for k, v in trace["result"].items()), f"终局冲突 {game['id']}")
    for move, expected in zip(moves, trace["rows"], strict=True):
        require(move["legal"] == expected["legal"], f"复盘合法集不符 {game['id']} {move['ply']}")
        if "exact" in expected:
            move["exact"] = expected["exact"]


def inspect_leaves(probe: Probe, games: list[Row], histories: list[list[Row]], step: int) -> None:
    """一批主赛全部完局后，才对实际树中采到的非终局叶重新看盘。结果永不回送搜索。"""
    samples = [
        (g["actions"][: m["ply"]] + sample["path"], sample)
        for g, history in zip(games, histories, strict=True)
        for m in history
        for sample in m.get("search", {}).get("samples", [])
    ]
    for i in range(0, len(samples), 32):
        batch = samples[i : i + 32]
        refs = probe("decide", prefixes=[path for path, _ in batch], method=method("A", step))
        for (_, sample), ref in zip(batch, refs, strict=True):
            sample["reference"] = {
                k: ref[k] for k in ("legal", "prior", "illegal_mass", "player", "value", "root_choice")
            }


def play(probe: Probe, match: Row, openings: list[Row], color: int) -> Row:
    """同一组合、左方同色的开局同步推理。无噪声和认输，实走后只向下一手交付动作历史。"""
    games = [
        dict(
            id=game_id(match["id"], o["id"], color),
            match=match["id"],
            opening=o["id"],
            color=color,
            actions=o["actions"].copy(),
            first=len(o["actions"]),
        )
        for o in openings
    ]
    histories = [[] for _ in games]
    active = list(range(len(games)))
    while active:
        ply = len(games[active[0]]["actions"])
        if ply % 20 == 0:
            print(f"  已走 {ply} 手，本批还有 {len(active)} 盘", flush=True)
        player = 1 if len(games[active[0]]["actions"]) % 2 == 0 else -1
        who = match["left" if player == color else "right"]
        rows = probe(
            "decide",
            prefixes=[games[i]["actions"] for i in active],
            method=who,
            sample=match["id"] == "main" and who["name"] == "B5",
        )
        pending = []
        for i, move in zip(active, rows, strict=True):
            game = games[i]
            require(move["player"] == player and move["ply"] == len(game["actions"]), "手数与执子方不符")
            move.update(game=game["id"], step=who["step"], method=who["name"])
            game["actions"].append(move["action"])
            histories[i].append(move)
            if "end" in move:
                game.update(move.pop("end"))
                audit(probe, game, histories[i])
            else:
                pending.append(i)
        active = pending
    if match["id"] == "main":
        inspect_leaves(probe, games, histories, match["left"]["step"])
    return dict(games=games, moves=[m for history in histories for m in history])


def diagnostic(probe: Probe, kind: str, game: Row, steps: list[int]) -> list[Row]:
    """保留旧题、真实时间留出和主赛轨迹三个互不合并的来源。"""
    old = kind == "old"
    rows = probe("diagnose", old=old, game=game, steps=steps)
    gid = game["id"] if kind == "match" else game["game_id"]
    expected = (
        game["slow"] if old else max(0, (len(game["actions"]) if kind == "match" else game["move_count"]) - 5)
    )
    require(len(rows) == expected, f"{kind} {gid} 行数 {len(rows)} != {expected}")
    for row in rows:
        row.update(
            kind=kind,
            game=gid,
            steps=steps,
            collector_step=game.get("model_step"),
            collector_version=game.get("model_version"),
        )
    return rows


def branch_positions(games: list[Row], source: Row) -> list[Row]:
    """主赛前 extension_pairs 对，固定手数取题，相同前缀只取一次。短局没有对应位置就不补。"""
    seen = set()
    positions = []
    plies = (2, 3, 4, 5) if source["fixture"] else (6, 27, 50, 81, 110, 139)
    for g in sorted(games, key=lambda x: x["id"]):
        if g["match"] != "main" or g["opening"] >= source["extension_pairs"]:
            continue
        for ply in plies:
            key = tuple(g["actions"][:ply])
            if ply < len(g["actions"]) and key not in seen:
                positions.append(dict(game=g["id"], ply=ply, prefix=list(key)))
                seen.add(key)
    return positions


def branches(probe: Probe, source: Row, positions: list[Row]) -> list[Row]:
    """从完全相同的前缀比较 B1…B5，强制候选后双方一律按 A@T 续弈，保留全谱。"""
    t = source["T"]
    a = method("A", t)
    roots = [p["prefix"] for p in positions]
    decisions = [
        probe("decide", prefixes=roots, method=method(f"B{d}", t, source["effective"]["slow"]))
        for d in range(1, 6)
    ]
    work = []
    for i, p in enumerate(positions):
        choices = [batch[i] for batch in decisions]
        first = choices[0]
        require(
            all(
                r["root_choice"] == first["root_choice"]
                and r["legal"] == first["legal"]
                and r["prior"] == first["prior"]
                for r in choices
            ),
            "同根预测不一致",
        )
        ranking = sorted(zip(first["legal"], first["prior"]), key=lambda pair: (-pair[1], pair[0]))
        candidates = {a for a, _ in ranking[:2]} | {r["action"] for r in choices}
        p.update(decisions=choices, outcomes=[])
        for action in sorted(candidates):
            path = p["prefix"] + [action]
            outcome = dict(action=action, actions=path)
            p["outcomes"].append(outcome)
            final = probe("after", actions=path)
            if final:
                outcome.update(final)
            else:
                work.append(outcome)
    while work:
        pending = []
        for j in range(0, len(work), 32):
            batch = work[j : j + 32]
            moves = probe("decide", prefixes=[r["actions"] for r in batch], method=a)
            for run, move in zip(batch, moves, strict=True):
                run["actions"].append(move["action"])
                if "end" in move:
                    run.update(move["end"])
                else:
                    pending.append(run)
        work = pending
    for p in positions:
        for row in p["outcomes"]:
            end = probe("after", actions=row["actions"])
            require(end and all(row[k] == v for k, v in end.items()), "分支续弈复盘失败")
    return positions
