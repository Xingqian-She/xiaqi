"""冻结输入的赛程、原子批次提交、续跑及归档。"""

import fcntl
import hashlib
import os
import platform
import re
import shutil
import zipfile
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .compare import comparable, difference, verified
from .files import (
    BINARY,
    HERE,
    INPUTS,
    ROOT,
    Probe,
    Row,
    digest,
    encode,
    lines,
    name_of,
    read,
    require,
    save,
    verify_files,
)
from .freeze import configure, select_batches
from .metrics import BOOTSTRAP_SEED, prediction_metrics
from .play import branch_positions, branches, diagnostic, play
from .report import KEYS, report, summarize
from .schedule import schedule


def results(parent: Path) -> list[tuple[int, Path]]:
    """按数字顺序列出现存结果，失败的也保留占号。"""
    paths = []
    for path in parent.iterdir():
        found = re.fullmatch(r"result(?:-([1-9][0-9]*))?", path.name)
        if found:
            paths.append((int(found[1] or 1), path))
    return sorted(paths)


def allocate(parent: Path) -> Path:
    """独占创建下一号，发生并发碰撞时重查。"""
    while True:
        n = max((i for i, _ in results(parent)), default=0) + 1
        path = parent / ("result" if n == 1 else f"result-{n}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue


def snapshot(path: Path | None) -> str:
    """对实际编译与调度来源取摘要，新运行另存代码副本，含尚未提交的文件。"""
    files = [
        ROOT / "CMakeLists.txt",
        ROOT / "docker/Dockerfile",
        ROOT / "docker/host_user.py",
        HERE / "CMakeLists.txt",
        HERE / "run.py",
    ]
    for base in (ROOT / "src", ROOT / "xiaqi", HERE / "src"):
        files.extend(
            f
            for f in base.rglob("*")
            if f.is_file() and f.suffix in {".h", ".cpp", ".py", ".sql", ".toml", ".txt", ".cmake"}
        )
    sha = hashlib.sha256()
    archive = zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) if path else None
    try:
        for f in sorted(files):
            data = f.read_bytes()
            name = f.relative_to(ROOT).as_posix()
            sha.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
            if archive:
                archive.writestr(name, data)
    finally:
        if archive:
            archive.close()
    return sha.hexdigest()


def environment(device: str) -> Row:
    """记录运行环境，避免把浮点轨迹差异归为算法变化。"""
    import torch

    return dict(
        device=device,
        gpu=torch.cuda.get_device_name() if device.startswith("cuda") else None,
        precision="FP32",
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        system=platform.platform(),
        binary=digest(BINARY),
    )


def select_input(parent: Path, name: str | None) -> Path:
    """只有一份完整清单时可省略名字，永不追踪训练目录。"""
    if name is None:
        inputs = [p.parent for p in parent.glob("*/input.json") if not p.parent.name.startswith(".")]
        require(len(inputs) == 1, f"找到 {len(inputs)} 份输入，请先 --freeze 或用 --input 指定清单")
        name = inputs[0].name
    root = parent / name_of(name)
    require(not root.is_symlink() and (root / "input.json").is_file(), f"找不到清单 {root}")
    return root


def questions(data: dict, s: Row) -> list[Row]:
    """按冻结批次给出每盘应有的题目数，保留零慢搜行和短棋。"""
    specs = []
    for kind, rows in data.items():
        for g in rows:
            old = kind == "old"
            specs.append(
                dict(
                    kind=kind,
                    game=g["game_id"],
                    length=g["move_count"],
                    result=g["black_result"],
                    steps=[s["H"], s["T"]] if old else [s["T"]],
                    expected=g["slow"] if old else max(g["move_count"] - 5, 0),
                    collector_step=g["model_step"],
                    collector_version=g["model_version"],
                )
            )
    return specs


def check_input(path: Path, s: Row, data: dict, openings: list[Row]) -> None:
    """开赛前复核角色、批次覆盖、共同开局和历史排除，避免长跑后才发现缺题。"""
    steps = s["milestones"]
    require(
        steps == sorted(set(steps))
        and steps[-1] == s["T"]
        and s["P"] == (steps[-2] if len(steps) > 1 else None)
        and set(s["archives"]) == {str(n) for n in steps},
        "权重角色或里程碑冲突",
    )
    rounds = read(path / "rounds.json")
    require(select_batches(s, rounds) == (s["H"], s["old_batches"], s["post_batches"]), "批次选择与水位冲突")
    for kind, rows in data.items():
        selected = {b["round_id"]: b for b in rounds if b["round_id"] in s[kind + "_batches"]}
        require(
            len(rows) == len({g["game_id"] for g in rows}) == sum(b["count"] for b in selected.values())
            and sum(g["slow"] for g in rows) == sum(b["slow"] for b in selected.values()),
            f"{kind} 棋局或慢搜手数缺失",
        )
        for g in rows:
            b = selected[g["round_id"]]
            require(
                g["model_version"] == b["model_version"]
                and g["model_step"] == b["model_step"]
                and b["first_id"] <= g["game_id"] <= b["last_id"],
                f"棋谱版本冲突 {g['game_id']}",
            )
    keys = {tuple(o["key"]) for o in openings}
    require(all(tuple(r["key"]) not in keys for r in lines(path / "history.jsonl")), "开局命中历史库")
    require(
        all(
            o["id"] == i
            and o["source"] == s["opening_source"]
            and o["rules"] == s["rules"]
            and len(o["actions"]) == s["opening_length"]
            for i, o in enumerate(openings)
        ),
        "开局来源或长度异常",
    )


def jobs(m: Row, data: dict) -> dict[str, Row]:
    """预排所有任务。分支题目的位置由已锁定的主赛取题规则决定。"""
    spec = {}
    n = m["batch"]
    for match in m["matches"]:
        for c in (1, -1):
            for i in range(0, match["pairs"], n):
                spec[f"{match['id']}.{c}.{i}"] = dict(
                    type="play", match=match, color=c, first=i, stop=min(i + n, match["pairs"])
                )
        if match["id"] == "main" and m["branches"]:
            for i in range(m["source"]["extension_pairs"]):
                spec[f"branch.{i}"] = dict(type="branch", opening=i)
    for kind, rows in data.items():
        for i in range(0, len(rows), 4):
            spec[f"{kind}.{i}"] = dict(type=kind, first=i, stop=min(i + 4, len(rows)))
    return spec


def compute(
    task: Row, m: Row, probe: Probe, data: dict, openings: list[Row], inputs: Path, main_games: list[Row]
) -> Row:
    """一批的完整证据。只有整个批次返回并写盘后才更新进度。"""
    s = m["source"]
    t = s["T"]
    kind = task["type"]
    output = {}
    if kind == "play":
        match = task["match"]
        probe.load(inputs, s, [match["left"]["step"], match["right"]["step"]])
        output = play(probe, match, openings[task["first"] : task["stop"]], task["color"])
        if match["id"] == "main":
            output["diagnostics"] = [r for g in output["games"] for r in diagnostic(probe, "match", g, [t])]
    elif kind == "branch":
        probe.load(inputs, s, [t])
        positions = [p for p in branch_positions(main_games, s) if int(p["game"].split("/")[1]) == task["opening"]]
        output["branches"] = branches(probe, s, positions) if positions else []
    else:
        steps = [s["H"], t] if kind == "old" else [t]
        probe.load(inputs, s, steps)
        output["diagnostics"] = [
            r for g in data[kind][task["first"] : task["stop"]] for r in diagnostic(probe, kind, g, steps)
        ]
    for row in output.get("diagnostics", []):
        row["metrics"] = prediction_metrics(row)
    return output


def assemble(root: Path, m: Row) -> None:
    """仅从通过摘要检查的批次生成标准逐项文件。中途失败时继续保留批次证据。"""
    files = {kind: (root / f"{kind}.jsonl").open("w", encoding="utf8") for kind in KEYS if kind != "openings"}
    try:
        for name in m["tasks"]:
            part = root / "parts" / name
            require(digest(part) == m["done"][name]["sha256"], f"批次损坏 {name}")
            for kind, rows in read(part).items():
                for row in rows:
                    files[kind].write(encode(row) + "\n")
    finally:
        for f in files.values():
            f.close()


def automatic(root: Path, m: Row, summary: Row) -> str:
    """最早完成的可比结果优先。基准自身损坏时明确报告，不能默默换基准。"""
    for _, other in results(root.parent):
        if other == root or not (other / "manifest.json").is_file():
            continue
        try:
            old = read(other / "manifest.json")
            if old.get("state") == "complete" and comparable(old, m):
                previous, prior = verified(other)
                return difference(other, root, previous, m, prior, summary)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return f"无法复核旧结果 {other.name}，未判定复现。{exc}"
    return "暂无已完成且输入、样本和任务相同的基准。"


def run(args: Namespace, *, parent: Path = HERE, inputs: Path = INPUTS, fixture: bool = False) -> Path:
    """新运行占新号。仅显式 --resume 可接续原编号，输入、代码、环境和任务必须一致。"""
    old = None
    if args.resume:
        require(re.fullmatch(r"result(?:-[1-9][0-9]*)?", args.resume), "只允许实验目录内的结果名")
        root = parent / args.resume
        require(not root.is_symlink(), "结果目录不能是链接")
        old = read(root / "manifest.json")
    source_dir = select_input(inputs, old["source"]["name"] if old else args.input)
    input_hash = digest(source_dir / "input.json")
    require(input_hash == (source_dir / "input.sha256").read_text().strip(), "输入清单摘要不符")
    s = read(source_dir / "input.json")
    require(s["format"] == 1 and s["fixture"] == fixture and s["name"] == source_dir.name, "输入类型不符")
    if old:
        require(old["input_hash"] == input_hash and old["source"] == s, "冻结清单已经改变")
    print(f"校验 {s['name']} 文件摘要，T={s['T']} P={s['P']} H={s['H']}", flush=True)
    verify_files(source_dir, s["files"])
    openings = list(lines(source_dir / "openings.jsonl"))
    data = {k: list(lines(source_dir / f"{k}.jsonl")) for k in ("old", "post")}
    check_input(source_dir, s, data, openings)
    device = "cpu" if fixture else "cuda"
    env = environment(device)
    with Probe() as probe:
        actual = configure(source_dir, probe, fixture)
        require(all(s[k] == v for k, v in actual.items()), "生效设置变化")
        require(
            len(openings) == s["pairs"]
            and len(set(tuple(o["key"]) for o in openings)) == len(openings)
            and all(probe("opening", actions=o["actions"]) == o["key"] for o in openings),
            "冻结开局异常",
        )
        if not old:
            root = allocate(parent)
        with (root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = root / "manifest.json"
            if old:
                m = read(state)
                require(m == old and m["state"] in ("running", "failed"), "只能继续未完成的原运行")
                require(
                    m["code_hash"] == snapshot(None)
                    and m["environment"] == env
                    and digest(root / "code.zip") == m["archive_hash"],
                    "代码或环境发生变化，请另开结果",
                )
                require(digest(root / "openings.jsonl") == s["files"]["openings.jsonl"], "结果开局已变化")
            else:
                suite = args.suite or "default"
                m = dict(
                    protocol=1,
                    started=datetime.now(timezone.utc).isoformat(),
                    source=s,
                    input_hash=input_hash,
                    suite=suite,
                    batch=args.batch or 16,
                    branches=args.branches,
                    matches=schedule(s, suite),
                    questions=questions(data, s),
                    code_hash=snapshot(root / "code.zip"),
                    git=os.getenv("VALIDATION_GIT", "不可用"),
                    archive_hash=digest(root / "code.zip"),
                    environment=env,
                    done={},
                    seconds=0.0,
                    statistics=dict(
                        seed=BOOTSTRAP_SEED,
                        repeats=10000,
                        random="Python MT19937 choices",
                        percentile="linear (n-1)*p",
                        unit="opening pair",
                    ),
                )
                (root / "parts").mkdir()
                shutil.copyfile(source_dir / "openings.jsonl", root / "openings.jsonl")
                m["tasks"] = list(jobs(m, data))
            tasks = jobs(m, data)
            require(m["tasks"] == list(tasks) and set(m["done"]) <= tasks.keys(), "任务列表已变化")
            m["state"] = "running"
            m.pop("error", None)
            save(state, m)
            print(
                f"{root.name} 共 {sum(x['pairs'] * 2 for x in m['matches'])} 盘，{len(tasks)} 批，"
                f"中断后用 python run.py --resume {root.name}",
                flush=True,
            )
            current = "准备"
            try:
                main_games = []
                for current, task in tasks.items():
                    part = root / "parts" / current
                    if current in m["done"]:
                        require(digest(part) == m["done"][current]["sha256"], f"已完成批次损坏 {current}")
                        if current.startswith("main."):
                            main_games.extend(read(part)["games"])
                        continue
                    print(f"[{len(m['done']) + 1}/{len(tasks)}] {current}", flush=True)
                    start = perf_counter()
                    chunk = compute(task, m, probe, data, openings, source_dir, main_games)
                    if current.startswith("main."):
                        main_games.extend(chunk["games"])
                    save(part, chunk)
                    elapsed = perf_counter() - start
                    m["done"][current] = dict(sha256=digest(part), seconds=elapsed)
                    m["seconds"] += elapsed
                    save(state, m)
                current = "汇总与复核"
                assemble(root, m)
                summary = summarize(root, m)
                save(root / "summary.json", summary)
                comparison = automatic(root, m, summary)
                save(root / "comparison.md", comparison + "\n")
                save(root / "report.md", report(m, summary, comparison))
                names = [f"{k}.jsonl" for k in KEYS] + ["code.zip", "summary.json", "comparison.md", "report.md"]
                m["files"] = {k: digest(root / k) for k in names}
                m["finished"] = datetime.now(timezone.utc).isoformat()
                m["state"] = "complete"
                save(state, m)
            except BaseException as error:
                m.update(state="failed", error=f"{current} {type(error).__name__} {error}")
                save(state, m)
                raise
            for name in tasks:
                (root / "parts" / name).unlink()
            (root / "parts").rmdir()
    print(f"已复核 {root.name}/report.md", flush=True)
    return root
