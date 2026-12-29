"""只用结果目录复核与生成报告，不读训练库或权重。"""

import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean
from typing import Iterator

from .files import Row, require
from .metrics import (
    Means,
    action_change,
    check_move,
    diagnostic_summary,
    interval,
    leaf_metrics,
    move_metrics,
    score,
)
from .play import branch_positions, game_id
from .schedule import method, schedule

KEYS = {
    "games": ("id",),
    "moves": ("game", "ply"),
    "diagnostics": ("kind", "game", "ply"),
    "branches": ("game", "ply"),
    "openings": ("id",),
}


def row_key(kind: str, row: Row) -> tuple:
    """与文件行序无关的唯一定位键。"""
    return tuple(row[k] for k in KEYS[kind])


def ordered(root: Path, kind: str) -> Iterator[Row]:
    """只索引键与文件偏移。按稳定顺序归约，避免把大批浮点向量一起读进内存。"""
    offsets = {}
    with (root / f"{kind}.jsonl").open("rb") as f:
        offset = 0
        for data in f:
            key = row_key(kind, json.loads(data))
            require(key not in offsets, f"{kind} 重复 {key}")
            offsets[key] = offset
            offset += len(data)
        for key in sorted(offsets):
            f.seek(offsets[key])
            yield json.loads(f.readline())


def check_result(row: Row, rules: Row) -> None:
    """核实完整终局计分与触发原因。导出前另有独立 GoEnv 复盘。"""
    actions = row["actions"]
    limit = rules["max_moves"]
    margin = float(row["black_margin"])
    double = actions[-2:] == [81, 81]
    require(
        len(actions) <= limit
        and all(type(a) is int and 0 <= a <= 81 for a in actions)
        and not any(a == b == 81 for a, b in zip(actions[:-2], actions[1:-1]))
        and (double or len(actions) == limit)
        and row["end_reason"] == ("two_passes" if double else "move_limit")
        and -81 <= margin + rules["komi"] <= 81
        and (margin + rules["komi"]).is_integer()
        and row["black_result"] == int(margin > 0) - int(margin < 0),
        "终局原因、结果或净目冲突",
    )


def branch_summary(root: Path, manifest: Row, games: list[Row]) -> Row:
    """比较同一前缀下的备选结果。根次选也续弈，同选位置不会被选择性删去。"""
    source = manifest["source"]
    positions = branch_positions(games, source) if manifest["branches"] else []
    totals = defaultdict(Means)
    for p, row in zip(positions, ordered(root, "branches"), strict=True):
        require(all(row[k] == p[k] for k in p) and len(row["decisions"]) == 5, "分支位置不符")
        key = f"{p['game']}/{p['ply']}"
        side = 1 if p["ply"] % 2 == 0 else -1
        outcomes = {}
        for run in row["outcomes"]:
            check_result(run, source["rules"])
            require(run["actions"][: p["ply"] + 1] == p["prefix"] + [run["action"]], f"{key} 强制落子错误")
            outcomes[run["action"]] = side * run["black_result"]
        first = row["decisions"][0]
        prior = dict(zip(first["legal"], first["prior"], strict=True))
        required = set(sorted(prior, key=lambda a: (-prior[a], a))[:2]) | {r["action"] for r in row["decisions"]}
        require(required == set(outcomes) and len(required) == len(row["outcomes"]), f"{key} 候选不全")
        for d, choice in enumerate(row["decisions"], 1):
            name = f"B{d}"
            check_move(choice, method(name, source["T"], source["effective"]["slow"]), key)
            require(
                choice["player"] == side
                and choice["ply"] == p["ply"]
                and choice["legal"] == first["legal"]
                and choice["prior"] == first["prior"],
                f"{key} 同根不符",
            )
            delta = action_change(choice, outcomes)
            delta["candidate_count"] = len(outcomes)
            delta["all_tied"] = len(set(outcomes.values())) == 1
            for label in (name, name + ("/black" if side == 1 else "/white"), f"{name}/ply-{p['ply']}"):
                totals[label].add(delta, key)
    return {name: acc.result() for name, acc in totals.items()}


def curves(source: Row, matches: Row) -> Row:
    """共用前 n 个开局，减去同开局主赛基准后按开局同步重采样。"""
    n = source["extension_pairs"]
    base = matches["main"]["pairs"][:n]
    out = {}
    for name, m in matches.items():
        scores = m["pairs"][:n]
        entry = dict(n=n, rate=fmean(scores), ci95=interval(tuple(scores)))
        if name == "main" or name.startswith(("budget-", "depth-")) or name == "C-A":
            diff = tuple(a - b for a, b in zip(scores, base, strict=True))
            entry.update(delta_main=fmean(diff), delta_ci95=interval(diff))
        out[name] = entry
    return out


def summarize(root: Path, manifest: Row) -> Row:
    """复算固定赛程，发现漏盘、错色、错视角、缺手或缺诊断题即失败。"""
    source = manifest["source"]
    matches = manifest["matches"]
    require(matches == schedule(source, manifest["suite"]), "赛程与协议不符")
    openings = list(ordered(root, "openings"))
    length = source["opening_length"]
    require(
        len(openings) == source["pairs"] == len({tuple(o["key"]) for o in openings})
        and all(
            o["id"] == i and len(o["actions"]) == length and o["rules"] == source["rules"]
            for i, o in enumerate(openings)
        ),
        "开局清单错误",
    )
    expected = {game_id(m["id"], i, c): (m, i, c) for m in matches for i in range(m["pairs"]) for c in (1, -1)}
    games = list(ordered(root, "games"))
    require([g["id"] for g in games] == sorted(expected), "赛程缺盘或多盘")
    groups = defaultdict(list)
    totals = defaultdict(Means)
    exact = defaultdict(Means)
    leaves = defaultdict(Means)
    hist = defaultdict(Counter)
    diag = {(s["kind"], s["game"]): s for s in manifest["questions"]}
    moves = groupby(ordered(root, "moves"), lambda m: m["game"])
    for g, (gid, group) in zip(games, moves, strict=True):
        match, i, c = expected[g["id"]]
        label = match["id"]
        actions = g["actions"]
        require(
            (g["match"], g["opening"], g["color"], gid) == (label, i, c, g["id"])
            and g["first"] == length
            and actions[:length] == openings[i]["actions"]
            and len(actions) > length,
            f"错色或开局不符 {gid}",
        )
        check_result(g, source["rules"])
        groups[label].append(g)
        if label == "main":
            diag["match", gid] = dict(
                length=len(actions),
                expected=max(0, len(actions) - 5),
                result=g["black_result"],
                steps=[source["T"]],
                collector_step=None,
                collector_version=None,
            )
        for j, row in zip(range(length, len(actions)), group, strict=True):
            side = 1 if j % 2 == 0 else -1
            role = "left" if side == c else "right"
            who = match[role]
            key = f"{gid}/{j}"
            require(
                (row["ply"], row["player"], row["method"], row["step"], row["action"])
                == (j, side, who["name"], who["step"], actions[j]),
                f"{key} 实走或执子方错误",
            )
            check_move(row, who, key)
            name = f"{label}/{role}"
            fields = move_metrics(row, side * g["black_result"])
            totals[name].add(fields, key)
            totals[name + ("/black" if side == 1 else "/white")].add(fields, key)
            if label == "main":
                stage = "early" if j < 54 else "middle" if j < 108 else "late"
                totals[f"{name}/{stage}"].add(fields, key)
            if "search" in row:
                for k in ("backups", "predicted", "terminals", "suffixes"):
                    hist[name + "/" + k].update(row["search"][k])
                if label == "main":
                    samples = row["search"].get("samples", [])
                    require(
                        [len(sample["path"]) for sample in samples]
                        == sorted(map(int, row["search"]["predicted"])),
                        f"{key} 缺少树内叶样本",
                    )
                    for sample in samples:
                        depth = str(len(sample["path"]))
                        leaf = leaf_metrics(sample, row)
                        leaves[depth].add(leaf, key)
                        leaves[depth + ("/selected" if leaf["selected_branch"] else "/other")].add(leaf, key)
            require(("exact" in row) == (source["rules"]["max_moves"] - j <= 2), f"{key} 穷举覆盖不符")
            if "exact" in row:
                outcomes = dict(zip(row["legal"], row["exact"], strict=True))
                require(set(outcomes.values()) <= {-1, 0, 1}, f"{key} 穷举标签无效")
                if "search" in row:
                    delta = action_change(row, outcomes)
                    delta["optimal_mass_gain"] = sum(
                        v[1] / who["budget"]
                        for v in row["search"]["visits"]
                        if outcomes[v[0]] == max(outcomes.values())
                    ) - sum(p for a, p in zip(row["legal"], row["prior"]) if outcomes[a] == max(outcomes.values()))
                else:
                    delta = dict(root_inferior=outcomes[row["action"]] < max(outcomes.values()))
                exact[name].add(delta, key)
                exact[f"{name}/remaining-{source['rules']['max_moves'] - j}"].add(delta, key)
    scores = {m["id"]: score(groups[m["id"]], m["pairs"]) for m in matches}
    diagnostics = diagnostic_summary(ordered(root, "diagnostics"), diag, source["effective"]["slow"])
    return dict(
        matches=scores,
        moves={k: m.result() for k, m in totals.items()},
        leaves={k: m.result() for k, m in leaves.items()},
        histograms={k: dict(h) for k, h in hist.items()},
        diagnostics=diagnostics,
        exact={k: m.result() for k, m in exact.items()},
        branches=branch_summary(root, manifest, games),
        curves=curves(source, scores) if manifest["suite"] == "full" else {},
    )


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.2%}"


def ci(bounds: list[float] | None) -> str:
    return "退化" if bounds is None else " 至 ".join(map(pct, bounds))


def report(m: Row, summary: Row, comparison: str) -> str:
    """保留条件、分母和负向变化。把不能评估的情况与无优势区分开。"""
    s = m["source"]
    main = summary["matches"]["main"]
    t, p, h = s["T"], s["P"], s["H"]
    w = s["archives"][str(t)]
    d = summary["diagnostics"]
    search = summary["moves"]["main/left"]
    counts = search["totals"]
    out = [
        "# Decoder 推演与搜索验证",
        "",
        f"本次使用 `{s['name']}` 的第 {t} 步，版本 `{w['model_version']}`，水位 {w['game_id']}。"
        f"开局取自{'冻结 T 的合法根先验采样' if s['opening_source'] == 'generated' else '后续完整自对弈批次'}。",
        "",
        "## 主对战",
        "",
        f"B5 对 A 共 {len(main['pairs'])} 对，左方 {main['w']} 胜 {main['d']} 和 {main['l']} 负。"
        f"得分率 **{pct(main['rate'])}**，配对 95% 区间 {ci(main['ci95'])}。{main['verdict']}。",
        f"左方共 {search['rows']} 手，根编码 {counts['root_encodings']} 次，树内重编码 {counts['reencoded']} 次。"
        f"共回传 {counts['backed']} 次，新非终局叶 {counts['new_predictions']} 个，规则终局新叶 {counts['new_terminals']} 个。"
        f"实际预测到第五手的占比 {pct(search['mean']['reached_five'])}。",
        "按开局对有放回抽样 10,000 次。退化表示所有配对同分，区间跨过 50% 时证据不足。结论只覆盖本次开局与权重。",
        "",
        "### B5 的判断怎样改变",
        "",
        "比较同一手的根价值和搜索回传均值。以落子方实战结果为参照，误差采用 Brier 分数，越低越好。"
        "实战由搜索参与，不能单凭预测误差的变化判断某手棋的优劣。",
        "",
        "|分组|手数|改选|根误差|搜索误差|更近|近似不变|更远|由错转对|由对转错|错向加深|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for suffix, title in [
        ("", "全部"),
        ("/black", "执黑"),
        ("/white", "执白"),
        ("/early", "前 54 手"),
        ("/middle", "第 55–108 手"),
        ("/late", "第 109 手起"),
    ]:
        block = summary["moves"].get("main/left" + suffix)
        if block:
            v = block["mean"]
            out.append(
                f"|{title}|{block['rows']}|{pct(v['changed'])}|{v['root_brier']:.5f}|{v['brier']:.5f}|"
                f"{pct(v['closer'])}|{pct(v['similar'])}|{pct(v['farther'])}|"
                f"{pct(v['corrected_sign'])}|{pct(v['lost_sign'])}|{pct(v['amplified_value'])}|"
            )
    out.extend(
        [
            "",
            "错向加深指原估值已偏向实战负方，搜索后更偏向该方。各比例以本组全部实走手为分母。"
            "价值为零或和棋不计入方向翻转。误差变化绝对值不超过 1e-6 计为近似不变。",
        ]
    )
    for metric, title in [("corrected_sign", "转对"), ("lost_sign", "转错"), ("amplified_value", "错向加深")]:
        if metric in search["examples"]:
            out.append(f"- {title}的首个样例为 `{search['examples'][metric]}`，末段为落子前手数。")
    out.extend(["", "## 根策略与旧标签", ""])
    if p is None:
        out.append("缺少前一有效归档，跨期根策略对战不可评估。")
    else:
        out.append(f"A@{t} 对 A@{p} 相隔 {t - p} 步，得分率 {pct(summary['matches']['student']['rate'])}。")
    if "old/T" in d:
        old = [q for q in m["questions"] if q["kind"] == "old"]
        out.append(
            f"H={h} 至 T={t}，相隔 {t - h} 步。共 {len(s['old_batches'])} 批、{len(old)} 盘，"
            f"其中 {sum(q['expected'] > 0 for q in old)} 盘有慢搜标签。"
            f"H 与旧搜索首选不同的比例为 {pct(1 - d['old/H']['mean']['agree'])}。"
            "正的 ΔCE 表示新权重更贴近旧标签。"
        )
        out.extend(
            [
                "",
                "|权重与分组|单位数|CE|ΔCE|首选一致|搜索首选概率|合法 TV|非法质量|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for slot in ("H", "T"):
            for suffix in ("", "/game", "/disagreement"):
                label = f"old/{slot}{suffix}"
                if label in d:
                    v = d[label]["mean"]
                    out.append(
                        f"|{label}|{d[label]['rows']}|{v['ce']:.5f}|{v['ce_gain']:.5f}|{pct(v['agree'])}|"
                        f"{pct(v['teacher_prob'])}|{v['label_tv']:.5f}|{pct(v['illegal_mass'])}|"
                    )
        out.append(
            "\n默认按位置计，game 先逐盘平均，disagreement 只取 H 与旧搜索首选不一致的位置。"
            "历史慢搜带噪声并周期重编码。水位只代表当时可见，无法证明实际采样或因果关系。"
        )
    else:
        out.append("没有匹配的完整旧题与有效慢搜行，标签拟合不可评估。")
    out.extend(
        [
            "",
            "## 搜索树里实际推演过的局面",
            "",
            "主赛每手每个实际触及的深度，取首个非终局新叶。整批完局后才重编码同一局面。"
            "这些样本反映搜索优先探索的分支。各深度样本不同，首选分歧无法直接判断哪一方正确。",
            "",
            "|深度|样本|首选分歧|策略 TV|非法质量|重看非法质量|价值绝对差|胜负方向相反|首手最终实走|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for depth in range(1, 6):
        group = summary["leaves"].get(str(depth))
        if not group:
            out.append(f"|{depth}|0|—|—|—|—|—|—|—|")
            continue
        v = group["mean"]
        out.append(
            f"|{depth}|{group['rows']}|{pct(v['changed'])}|{v['tv']:.4f}|{pct(v['illegal_mass'])}|"
            f"{pct(v['reference_illegal_mass'])}|{v['abs_dv']:.4f}|{pct(v['opposite_sign'])}|"
            f"{pct(v['selected_branch'])}|"
        )
    out.extend(
        [
            "",
            "## 同一目标位置的预测",
            "",
            "d=0 为重新看盘。各深度面向目标执子方。相对 d=0，终局误差变化在 ±1e-6 内记作近似不变。"
            "错向加深表示原先已偏向负方，此后更偏向负方。实战胜负受后续走法影响。",
        ]
    )
    for kind, title in (("post", "时间留出棋谱"), ("match", "本次主赛轨迹")):
        out.extend(["", f"### {title}", ""])
        if f"{kind}/0" not in d:
            out.append("没有完整批次或五手后的非终局位置，不可评估。")
            continue
        out.extend(
            [
                "|深度|位置|改选|策略 TV|非法质量|价值绝对差|Brier|更近|近似不变|更远|错向加深|慢搜行|CE|",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for depth in range(6):
            group = d[f"{kind}/{depth}"]
            v = group["mean"]
            ce = f"{v['ce']:.5f}" if "ce" in v else "—"
            out.append(
                f"|{depth}|{group['rows']}|{pct(v['changed'])}|{v['tv']:.4f}|{pct(v['illegal_mass'])}|"
                f"{v['abs_dv']:.4f}|{v['brier']:.5f}|{pct(v['closer'])}|{pct(v['similar'])}|"
                f"{pct(v['farther'])}|{pct(v['amplified_value'])}|{group['n'].get('ce', 0)}|{ce}|"
            )
    for title, key, explain in [
        ("手数上限前的穷举", "exact", "只看距硬上限一两手的非终局。对手取最不利应手，同胜负的动作并列。"),
        ("同根候选续弈", "branches", "强制候选后双方都按 A@T 走到底。仅对这套续弈和已测候选成立。"),
    ]:
        out.extend(["", "## " + title, "", explain])
        rows = {
            k: x
            for k, x in summary[key].items()
            if "improved" in x["mean"] and ("/" not in k if key == "branches" else "remaining-" not in k)
        }
        if not rows:
            out.append("未安排或无对应位置。")
            continue
        out.extend(
            [
                "",
                "|选手|位置|改善|变差|同选|换着同分|原首选较差|同选且较差着份额升高|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, group in rows.items():
            v = group["totals"]
            out.append(
                f"|{name}|{group['rows']}|{v['improved']}|{v['harmed']}|{v['same_action']}|"
                f"{v['changed_tie']}|{v['root_inferior']}|{v['amplified_choice']}|"
            )
        out.append("\n末列是同选的子集。根先验与访问份额来自不同机制，份额升高不等于胜率变高。")
    out.extend(
        [
            "",
            "## 赛程与分色统计",
            "",
            "除 main 外均为探索。净目和得分都从左方看，和棋计半分。完整选手定义见 manifest.json。",
            "",
            "|组合|左方|右方|对数|胜/和/负|得分|区间|执黑|执白|平均净目|平均手数|双停/上限|",
            "|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for match in m["matches"]:
        name = match["id"]
        v = summary["matches"][name]
        left, right = (match[k]["name"] + "@" + str(match[k]["step"]) for k in ("left", "right"))
        out.append(
            f"|{name}|{left}|{right}|{match['pairs']}|{v['w']}/{v['d']}/{v['l']}|{pct(v['rate'])}|"
            f"{ci(v['ci95'])}|{pct(v['black']['rate'])}|{pct(v['white']['rate'])}|{v['margin']:.2f}|"
            f"{v['length']:.1f}|{v['endings'].get('two_passes', 0)}/{v['endings'].get('move_limit', 0)}|"
        )
    out.extend(
        [
            "",
            "### 实走和搜索开销",
            "",
            "每行只计该选手在这场的实走手。深度按真实根起算。重编码仅统计树内，停一手包含终局 pass。",
            "",
            "|组合与位置|手数|停一手|合法先验均分|回传|非终局新叶|终局新叶|重编码|最深非终局叶|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for match in m["matches"]:
        for side in ("left", "right"):
            name = match["id"] + "/" + side
            if name not in summary["moves"]:
                continue
            moves = summary["moves"][name]
            counts = moves["totals"]
            max_depth = max(map(int, summary["histograms"].get(name + "/predicted", {})), default=0)
            out.append(
                f"|{name}|{moves['rows']}|{pct(moves['mean']['passed'])}|{counts['fallback']}|"
                f"{counts.get('backed', 0)}|{counts.get('new_predictions', 0)}|"
                f"{counts.get('new_terminals', 0)}|{counts.get('reencoded', 0)}|{max_depth}|"
            )
    if summary["curves"]:
        out.extend(
            [
                "",
                "### 共同开局上的对照",
                "",
                "|组合|对数|得分|区间|相对主赛|配对差区间|",
                "|---|---:|---:|---|---:|---|",
            ]
        )
        for name, v in summary["curves"].items():
            diff = ci(v["delta_ci95"]) if "delta_main" in v else "—"
            out.append(f"|{name}|{v['n']}|{pct(v['rate'])}|{ci(v['ci95'])}|{pct(v.get('delta_main'))}|{diff}|")
    out.extend(
        [
            "",
            "## 审计与复跑",
            "",
            f"输入摘要 `{m['input_hash']}`，配置摘要 `{s['identity']['config_hash']}`。",
            f"归档 {s['milestones']}，缺档 {s['log']['missing']}。认输策略 {s['policy']}，"
            f"数据库自动决策 {s['resign_decisions']} 条，库内终局 {s['endings']}。"
            f"日志中有 {len(s['log']['starts'])} 条启动记录，无法据此排除日志缺失。",
            f"时间留出候选 {s['candidates']}，去重后 {s['eligible']}，排除 {s['rejected']}。",
            f"运行设备与环境 `{m['environment']}`。已完成批次合计耗时 {m['seconds']:.1f} 秒。",
            "逐手访问、深度直方图、分色误差、pass 比例和首例定位在 moves.jsonl 与 summary.json。"
            "耗时包含同步和记录开销，只比较同预算棋力。",
            "",
            comparison,
            "",
        ]
    )
    return "\n".join(out)
