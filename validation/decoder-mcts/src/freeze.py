"""源实验停机后只读取得一致副本。所有数据库操作、CRC 校验和推理都在副本上进行。"""

import fcntl
import os
import pwd
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from xiaqi.experiment import game_rules, read_config, selfplay_fields

from .files import (
    INPUTS,
    ROOT,
    Probe,
    Row,
    digest,
    encode,
    lines,
    name_of,
    require,
    save,
)

MODEL_A = {
    "experiment_id": "8d768720ccd849058514e0ced5e8d93b",
    "config_hash": "0cd559bdf61fb32dc67a5cd48bf5b23b07f56709e1a2f2304226dc219164798d",
}
SEED = 20261227


def configure(root: Path, probe: Probe, fixture: bool = False) -> Row:
    """从 TOML 重算身份，从引擎获取生效规则。fixture 只在临时小模型验收使用。"""
    config = read_config(root, new=False)
    if not fixture:
        require(config.identity == MODEL_A, "不是约定的 model-a 训练轨迹")
    settings = probe("config", config=config.engine_settings)
    require(config.resign_policy == "fixed" and settings["resign_enabled"] is False, "认输设置冲突")
    require(config.archive_interval_steps == (1 if fixture else 100), "归档周期冲突")
    require(settings["budget_mode"] == "mixed", "要求混合预算棋谱")
    return dict(
        identity=config.identity,
        interval=config.archive_interval_steps,
        policy=config.resign_policy,
        effective=settings,
        rules=game_rules(settings),
    )


def inventory(root: Path, base: Row) -> tuple[dict[int, Row], Row]:
    """盘点成功发布的归档与缺口，不按 latest.json 推测可用性。遇冲突拒绝猜测版本。"""
    published = {}
    log = root / "events.jsonl"
    info = dict(starts=[], errors=[], missing=[], repeated=[], log_sha256=digest(log))
    for event in lines(log):
        kind = event["kind"]
        if kind == "start":
            config = event["config"]
            play = selfplay_fields(config["engine_settings"]["selfplay"], 9)
            engine = config["engine_settings"]["engine"]
            require(
                config.get("resign_policy", "fixed") == "fixed"
                and not play.get("resign_enabled")
                and config["archive_interval_steps"] == base["interval"]
                and all(engine.get(k) == v for k, v in base["identity"].items()),
                f"运行配置冲突 {event['run_id']}",
            )
            info["starts"].append([event["run_id"], event["time"]])
        elif kind == "resign_decision":
            raise ValueError(f"发现自动认输决策 {event}")
        elif kind == "archive_error":
            info["errors"].append(event)
        elif kind == "archive":
            step = event["model_step"]
            path = root / event["path"]
            require(
                path.parent == root / "weights"
                and step >= 0
                and step % base["interval"] == 0
                and event["weights_only"]
                and all(event[k] == v for k, v in base["identity"].items()),
                f"归档来源不符 {path}",
            )
            if step in published:
                require(
                    published[step]["snapshot_id"] == event["snapshot_id"]
                    and published[step]["model_version"] == event["model_version"]
                    and published[step]["path"] == event["path"],
                    f"同一步多版本 {step}",
                )
                info["repeated"].append(step)
            published[step] = event
    files = {str(p.relative_to(root)) for p in (root / "weights").glob("*.pt")}
    extra = files - {e["path"] for e in published.values()}
    require(not extra, f"缺少成功发布记录的权重 {extra}")
    available = {n: e for n, e in published.items() if e["path"] in files}
    require(bool(available), "缺少有效周期归档")
    info["missing"] = sorted(set(range(0, max(published) + 1, base["interval"])) - available.keys())
    info["events"] = list(published.values())
    return available, info


def cold_copy(root: Path, dest: Path, db: Path, probe: Probe, step: int | None, fixture: bool) -> Row:
    """复用 .writer.lock 的非阻塞独占协议，只读打开。复制结束即释放，绝不启动源数据库。"""
    data = root / "postgresql"
    require(not root.is_symlink() and not data.is_symlink(), "不支持链接的实验目录")
    with (root / ".writer.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("源实验仍被占用，请在完全停机后冻结") from error
        require(not (data / "postmaster.pid").exists(), "源数据库仍在运行或异常退出")
        pg = Path(shutil.which("pg_ctl")).resolve().with_name("pg_controldata")
        status = subprocess.check_output([pg, data], text=True, env={**os.environ, "LC_ALL": "C"})
        require(
            any(
                line.startswith("Database cluster state:") and line.split(":", 1)[1].strip() == "shut down"
                for line in status.splitlines()
            ),
            "数据库未正常停机",
        )
        require(not any(p.is_symlink() for p in data.rglob("*")), "不支持外置表空间或链接")
        for name in ("config.toml", "experiment.json"):
            shutil.copyfile(root / name, dest / name)
        base = configure(dest, probe, fixture)
        available, logs = inventory(root, base)
        t = max(available) if step is None else step
        require(t in available, f"指定归档 {t} 不存在，可用 {sorted(available)}")
        steps = sorted(n for n in available if n <= t)
        for n in steps:
            src = root / available[n]["path"]
            require(not src.is_symlink(), f"权重不能是链接 {src}")
            shutil.copyfile(src, dest / f"{n}.pt")
        shutil.copytree(data, db, copy_function=shutil.copyfile)
    print(f"已释放源实验锁，开始核对 {len(steps)} 个归档和停机副本", flush=True)
    archives = {}
    last = 0
    for n in steps:
        meta = probe("verify", path=str(dest / f"{n}.pt"))
        require(
            all(available[n][key] == value for key, value in meta.items())
            and meta["model_step"] == n
            and meta["game_id"] >= last,
            f"权重内容与发布或水位冲突 {n}",
        )
        last = meta["game_id"]
        archives[str(n)] = meta
    return dict(
        base,
        T=t,
        P=steps[-2] if len(steps) > 1 else None,
        archives=archives,
        milestones=steps,
        log=logs,
        fixture=fixture,
    )


@contextmanager
def offline_database(db: Path) -> Iterator[psycopg.Connection]:
    """只启动容器 /tmp 下的停机副本，借用只读事务和私有 socket，退出时完整关库。"""
    require(db.parent.parent == Path("/tmp") and db.name == "postgresql", "只允许临时数据库副本")
    if os.geteuid() == 0:
        owner = pwd.getpwnam("postgres")
        os.chmod(db.parent, 0o711)
        for p in [db, *db.rglob("*")]:
            os.chown(p, owner.pw_uid, owner.pw_gid)
    os.chmod(db, 0o700)
    with subprocess.Popen(
        [sys.executable, "-m", "xiaqi.database.server", db, "resume"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as server:
        try:
            sock = server.stdout.readline().strip()
            require(bool(sock), "无法启动停机副本")
            with psycopg.connect(
                host=sock, port=5432, user="xiaqi", dbname="postgres", row_factory=dict_row
            ) as conn:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                yield conn
        finally:
            server.stdin.close()
            code = server.wait()
        require(code == 0, "停机副本关闭异常")


def select_batches(source: Row, batches: list[Row]) -> tuple[int | None, list[int], list[int]]:
    """返回 H、旧题批次及最多四个后续完整批次。严格按权重版本与水位筛选。"""
    t = source["T"]
    weights = source["archives"]
    end = weights[str(t)]
    full = [b for b in batches if b["count"] == b["target"]]
    posts = [
        b["round_id"]
        for b in full
        if b["first_id"] > end["game_id"]
        and (b["model_step"] > t or (b["model_step"] == t and b["model_version"] == end["model_version"]))
    ][:4]
    for h in reversed(source["milestones"][:-1]):
        archive = weights[str(h)]
        found = [
            b
            for b in full
            if b["model_step"] == h
            and b["model_version"] == archive["model_version"]
            and archive["game_id"] < b["first_id"] <= b["last_id"] <= end["game_id"]
        ]
        if sum(b["slow"] for b in found):
            return h, [b["round_id"] for b in found], posts
    return None, [], posts


def export(conn: psycopg.Connection, path: Path, source: Row, probe: Probe) -> tuple[set, list[Row]]:
    """整盘核验后关联批次。保留历史查重依据和诊断所需原始行，排除未完成批次。"""
    require(
        conn.execute("SELECT experiment_id,config_hash FROM experiment WHERE format=4").fetchone()
        == source["identity"],
        "棋谱库身份不符",
    )
    if conn.execute("SELECT to_regclass('resign_rounds') AS tab").fetchone()["tab"]:
        conflict = conn.execute("SELECT round_id FROM resign_rounds LIMIT 1").fetchone()
        require(not conflict, f"发现认输决策 {conflict}")
    batches = conn.execute("""
        SELECT r.*, count(g.game_id) AS count, min(game_id) AS first_id, max(game_id) AS last_id,
               min(opening) AS lo, max(opening) AS hi
        FROM rounds r LEFT JOIN games g USING (round_id)
        GROUP BY r.round_id ORDER BY r.round_id
    """).fetchall()
    lookup = {b["round_id"]: b for b in batches}
    for b in batches:
        require(
            b["board_size"] == 9 and (not b["count"] or 0 <= b["lo"] <= b["hi"] < b["target"]),
            f"批次范围错误 {b['round_id']}",
        )
        b.update(slow=0, fast=0)
    end = source["archives"][str(source["T"])]["game_id"]
    length = source["opening_length"]
    history, boundary, endings = set(), 0, Counter()
    ids = {0}
    with conn.cursor(name="validated") as cur, (path / "history.jsonl").open("w", encoding="utf8") as out:
        cur.execute("SELECT * FROM games ORDER BY game_id")
        for row in cur:
            gid = row["game_id"]
            require(row["round_id"] in lookup, f"无批次归属 game_id={gid}")
            b = lookup[row["round_id"]]
            check = probe("inspect", game=row, length=length)
            b["slow"] += check["slow"]
            b["fast"] += check["fast"]
            endings[row["end_reason"]] += 1
            ids.add(gid)
            boundary = gid
            if gid <= end and row["move_count"] >= length:
                history.add(tuple(check["key"]))
                out.write(encode(dict(game_id=gid, key=check["key"])) + "\n")
            if gid % 2000 == 0:
                print(f"已整盘复核至 game_id={gid}", flush=True)
    require(all(a["game_id"] in ids for a in source["archives"].values()), "训练水位不在此棋谱库")
    h, old, post = select_batches(source, batches)
    source.update(
        H=h,
        old_batches=old,
        post_batches=post,
        db_max_id=boundary,
        endings=dict(endings),
        db_games=len(ids) - 1,
        resign_decisions=0,
    )
    save(path / "rounds.json", batches)
    candidates = []
    for name, chosen in (("old", old), ("post", post)):
        with (path / f"{name}.jsonl").open("w", encoding="utf8") as out:
            rows = conn.execute(
                """SELECT g.*, r.model_version FROM games g JOIN rounds r USING(round_id)
                                   WHERE round_id = ANY(%s) ORDER BY game_id""",
                (chosen,),
            )
            for row in rows:
                meta = probe("inspect", game=row, length=length)
                row.update(slow=meta["slow"], fast=meta["fast"])
                if name == "post":
                    candidates.append(
                        dict(id=row["game_id"], actions=meta["prefix"], key=meta["key"], length=row["move_count"])
                    )
                out.write(encode(row) + "\n")
    return history, candidates


def openings(path: Path, source: Row, probe: Probe, history: set, candidates: list[Row]) -> None:
    """先尝试完整留出批次，不足则整份由 T 的根先验采样。拒绝按胜负或访问数挑选。"""
    n, length = source["pairs"], source["opening_length"]
    rejected = Counter()
    unique = {}
    for row in candidates:
        key = tuple(row["key"])
        if row["length"] <= length:
            rejected["short"] += 1
        elif key in history:
            rejected["historical"] += 1
        elif key in unique:
            rejected["duplicate"] += 1
        else:
            unique[key] = row
    rng = random.Random(SEED)
    mode = "held_out" if len(unique) >= n else "generated"
    source.update(
        opening_source=mode,
        seed=SEED,
        sampling="Python MT19937 shuffle/choices",
        candidates=len(candidates),
        eligible=len(unique),
        attempt_limit=n * 100,
    )
    if mode == "held_out":
        ordered = sorted(unique)
        rng.shuffle(ordered)
        chosen = [unique[k] for k in ordered[:n]]
    else:
        from .schedule import method

        t = source["T"]
        probe.load(path, source, [t])
        chosen, seen = [], set()
        for start in range(0, n * 100, 16):
            batch = {i: [] for i in range(start + 1, min(start + 16, n * 100) + 1)}
            for _ in range(length):
                if not batch:
                    break
                predictions = probe("decide", prefixes=list(batch.values()), method=method("A", t))
                for i, p in zip(list(batch), predictions, strict=True):
                    a = rng.choices(p["legal"], p["prior"])[0]
                    batch[i].append(a)
                    if len(batch[i]) >= 2 and batch[i][-2:] == [81, 81]:
                        del batch[i]
                        rejected["generated_short"] += 1
            for i, actions in batch.items():
                key = tuple(probe("opening", actions=actions))
                if key in history or key in seen:
                    rejected["generated_history" if key in history else "generated_duplicate"] += 1
                    continue
                chosen.append(dict(id=i, actions=actions, key=key))
                seen.add(key)
                if len(chosen) == n:
                    break
            if len(chosen) == n:
                break
        require(len(chosen) == n, f"生成开局达到上限，仅 {len(chosen)}/{n}")
    source["rejected"] = dict(rejected)
    with (path / "openings.jsonl").open("w", encoding="utf8") as f:
        for i, item in enumerate(chosen):
            f.write(
                encode(
                    dict(
                        id=i,
                        source=mode,
                        source_id=item["id"],
                        actions=item["actions"],
                        key=item["key"],
                        rules=source["rules"],
                    )
                )
                + "\n"
            )


def freeze(
    name: str,
    step: int | None = None,
    *,
    root: Path = ROOT / "runs/model-a",
    parent: Path = INPUTS,
    fixture: bool = False,
) -> Path:
    """创建全新清单，写完才发布。默认收集所有里程碑，测试路径须显式传入。"""
    target = parent / name_of(name)
    parent.mkdir(parents=True, exist_ok=True)
    require(not target.exists(), f"已有输入 {target}，请使用新名字")
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=parent) as tmp, Probe() as probe:
        path = Path(tmp)
        with tempfile.TemporaryDirectory(dir="/tmp") as scratch:
            db = Path(scratch) / "postgresql"
            source = cold_copy(root, path, db, probe, step, fixture)
            source.update(
                name=name,
                frozen_at=datetime.now(timezone.utc).isoformat(),
                python=sys.version,
                opening_length=2 if fixture else 6,
                pairs=3 if fixture else 100,
                extension_pairs=2 if fixture else 24,
                format=1,
            )
            with offline_database(db) as conn:
                history, candidates = export(conn, path, source, probe)
        openings(path, source, probe, history, candidates)
        source["files"] = {p.name: digest(p) for p in sorted(path.iterdir())}
        save(path / "input.json", source)
        save(path / "input.sha256", digest(path / "input.json") + "\n")
        path.rename(target)
    print(
        f"输入 {name} 已冻结，T={source['T']} P={source['P']} H={source['H']}，"
        f"开局 {source['opening_source']}，后续完整批次 {source['post_batches']}"
    )
    return target
