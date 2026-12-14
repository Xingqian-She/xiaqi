"""在一个实验的独占写锁内管理 PostgreSQL 实例和棋谱事务。"""

import json
import random
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..experiment import LockedExperiment
from ..resignation import WINDOW, Decision, decide, merge_trials


class Game(TypedDict):
    """一盘完整棋谱。步数是采棋权重版本，手数含 pass，胜负按黑方视角取 -1/0/+1。"""

    model_step: int
    board_size: int
    komi: float
    ko_rule: str
    max_moves: int
    move_count: int
    black_result: int
    end_reason: Literal["two_passes", "move_limit", "resignation"]
    record_text: str


class DeliveredGame(Game):
    """调度器交付的完整棋谱。开局序号属于整轮，collection_id 只标记本次请求。"""

    round_id: int
    collection_id: int
    opening: int


class CommittedGame(Game):
    """已提交棋谱，比输入行多一个数据库分配的正整数主键。"""

    game_id: int


COLUMNS = tuple(Game.__annotations__)
SELECT_GAMES = "SELECT game_id, " + ", ".join(COLUMNS) + " FROM games"
INSERT_GAME = (
    "INSERT INTO games ("
    + ", ".join(COLUMNS)
    + ") VALUES ("
    + ", ".join(["%s"] * len(COLUMNS))
    + ") RETURNING game_id"
)


@dataclass(frozen=True)
class Round:
    """逻辑轮次的数据库快照。missing 为尚未提交的整轮开局序号，升序且可不连续。"""

    id: int
    version: str
    step: int
    target: int
    selected: list[int]
    missing: list[int]


class GameStore:
    """借用 open_database 管理的 autocommit 连接；仅串行调用。采集期间由唯一提交工作者独占，排空后归还。"""

    def __init__(self, connection: psycopg.Connection) -> None:
        if not connection.autocommit:
            raise ValueError("棋谱连接须开启 autocommit，逐盘开始独立事务")
        self._connection = connection
        self._dsn = connection.info.dsn
        self._has_policy = connection.execute("SELECT to_regclass('resign_rounds') IS NOT NULL AS ok").fetchone()["ok"]

    def dumper(self) -> Callable[[Path], None]:
        """在交给提交工作者前取得导出函数。库关闭前可从其他线程调用，pg_dump 自建只读连接。"""
        dsn = self._dsn

        def dump(destination: Path) -> None:
            subprocess.run(["pg_dump", "-Fc", "--no-owner", "--no-acl", "-f", str(destination),
                            "--dbname", dsn], check=True, timeout=1200)
            subprocess.run(["pg_restore", "--file=/dev/null", str(destination)], check=True, timeout=1200)

        return dump

    def resignation(self, turn: Round, *, auto: bool) -> Decision | None:
        """开局前持久化决策。补采只读已提交名单，旧的未完成轮次按原固定规则走完。"""
        if not self._has_policy:
            if not auto:
                return None
            # v3 库按需增加独立表，不改旧棋谱、快照或实验身份。
            self._connection.execute(
                "CREATE TABLE resign_rounds (round_id bigint PRIMARY KEY REFERENCES rounds, "
                "decision jsonb NOT NULL, reported integer NOT NULL DEFAULT 0, report jsonb)"
            )
            self._has_policy = True
        prior = self._connection.execute(
            "SELECT decision FROM resign_rounds WHERE round_id=%s", (turn.id,)
        ).fetchone()
        if prior:
            return Decision(**prior["decision"])
        if not auto or len(turn.missing) < turn.target:
            return None
        history = self._connection.execute(
            "SELECT report FROM resign_rounds JOIN rounds USING (round_id) "
            "WHERE reported=target AND target=%s AND report IS NOT NULL AND round_id<%s "
            "AND model_step<=%s ORDER BY round_id DESC LIMIT %s",
            (turn.target, turn.id, turn.step, WINDOW + 1),
        )
        decision = decide([row["report"] for row in history], turn.target, random.SystemRandom())
        self._connection.execute("INSERT INTO resign_rounds(round_id,decision) VALUES(%s,%s)",
                                 (turn.id, Jsonb(decision.fields())))
        return decision

    def record_trials(self, turn: Round, decision: Decision, report: dict, games: list[DeliveredGame]) -> None:
        """提交核对成功后串行合并一次请求。旧片段缺失时整轮不再参与校准，不能重复累计。"""
        previous = self._connection.execute(
            "SELECT reported,report FROM resign_rounds WHERE round_id=%s", (turn.id,)
        ).fetchone()
        if previous["reported"] != turn.target - len(turn.missing):
            return
        allowed = set(decision.allowed)
        resigned = [g for g in games if g["end_reason"] == "resignation"]
        if any(g["opening"] not in allowed for g in resigned):
            raise RuntimeError("发生名单外认输")
        decision.validate(report, len(games), sum(g["opening"] in allowed for g in games), len(resigned))
        merged = merge_trials(previous["report"], report)
        self._connection.execute(
            "UPDATE resign_rounds SET reported=reported+%s, report=%s WHERE round_id=%s",
            (len(games), Jsonb(merged), turn.id),
        )

    def find_round(self, version: str) -> Round | None:
        """查询当前权重最后一个未跳过的混合轮。旧权重采集记录不抵扣本轮。"""
        row = self._connection.execute(
            "SELECT * FROM rounds WHERE model_version=%s AND mixed AND NOT skipped ORDER BY round_id DESC LIMIT 1",
            (version,),
        ).fetchone()
        if not row:
            return None
        done = {
            r["opening"]
            for r in self._connection.execute("SELECT opening FROM games WHERE round_id=%s", (row["round_id"],))
        }
        if any(not 0 <= i < row["target"] for i in done):
            raise ValueError("数据库含越界的开局序号")
        return Round(
            row["round_id"],
            version,
            row["model_step"],
            row["target"],
            row["selected"],
            [i for i in range(row["target"]) if i not in done],
        )

    def new_round(self, version: str, step: int, target: int, selected: list[int], mixed: bool) -> Round:
        """持久化整轮抽样名单，未提交的开局不会计入进度。"""
        row = self._connection.execute(
            "INSERT INTO rounds(model_version,model_step,target,selected,mixed) VALUES(%s,%s,%s,%s,%s) RETURNING round_id",
            (version, step, target, selected, mixed),
        ).fetchone()
        return Round(row["round_id"], version, step, target, selected, list(range(target)))

    def reserve(self, round_id: int) -> int:
        """发出采棋命令之前提交独立序号，失败或中断后再申请新的序号。"""
        return self._connection.execute(
            "INSERT INTO collections(round_id) VALUES(%s) RETURNING collection_id", (round_id,)
        ).fetchone()["collection_id"]

    def skip(self, round_id: int) -> None:
        """本轮终了时起点不足，永久跳过本轮更新。"""
        self._connection.execute("UPDATE rounds SET skipped=true WHERE round_id=%s", (round_id,))

    def validate_progress(self, game_id: int, round_id: int, step: int) -> int:
        """核对检查点训练所见棋谱及待更新轮次。返回来源步数高于恢复步的棋谱数。"""
        if (
            game_id
            and not self._connection.execute("SELECT 1 FROM games WHERE game_id=%s", (game_id,)).fetchone()
        ):
            raise RuntimeError(f"数据库缺少训练水位棋谱 {game_id}")
        if (
            round_id
            and not self._connection.execute(
                "SELECT 1 FROM rounds r WHERE round_id=%s AND mixed AND NOT skipped AND model_step<%s "
                "AND target=(SELECT count(*) FROM games g WHERE g.round_id=r.round_id)",
                (round_id, step),
            ).fetchone()
        ):
            raise RuntimeError(f"数据库缺少待更新的完整轮次 {round_id}")
        return self._connection.execute(
            "SELECT count(*) AS n FROM games WHERE model_step>%s", (step,)
        ).fetchone()["n"]

    def resolve(self, game: DeliveredGame) -> int | None:
        """提交结果不明时用独立连接核对整盘内容和业务键，绝不盲重发。"""
        with psycopg.connect(self._dsn, row_factory=dict_row, connect_timeout=5) as conn:
            row = conn.execute(
                SELECT_GAMES + " WHERE round_id=%s AND opening=%s AND collection_id=%s",
                (game["round_id"], game["opening"], game["collection_id"]),
            ).fetchone()
        if row and all(row[k] == game[k] for k in COLUMNS):
            return row["game_id"]
        return None

    def append_game(self, game: Game | DeliveredGame) -> int:
        """提交一盘带元信息的原始棋谱，COMMIT 成功后返回数据库分配的 ID。

        连接或提交异常直接交给调用者，提交结果不明时应以库中实际行核对。
        """
        values = tuple(game[name] for name in COLUMNS)
        statement = INSERT_GAME
        if "round_id" in game:
            statement = (
                "INSERT INTO games ("
                + ", ".join(COLUMNS)
                + ",round_id,collection_id,opening) VALUES ("
                + ", ".join(["%s"] * (len(COLUMNS) + 3))
                + ") RETURNING game_id"
            )
            values += (game["round_id"], game["collection_id"], game["opening"])
        if self._connection.info.transaction_status != TransactionStatus.IDLE:
            raise RuntimeError("逐盘提交须在外层事务之外调用")
        with self._connection.transaction(), self._connection.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(statement, values).fetchone()
        return row["game_id"]

    def pages(self, page_size: int) -> Iterator[list[CommittedGame]]:
        """按 game_id 降序用游标逐页读已提交的整盘，页大小为正，可在达到起点目标后停止。"""
        if type(page_size) is not int or page_size < 1:
            raise ValueError("page_size must be positive")
        before = None
        while True:
            where = "" if before is None else " WHERE game_id < %s"
            args = (page_size,) if before is None else (before, page_size)
            with self._connection.cursor(row_factory=dict_row) as cursor:
                rows = cursor.execute(SELECT_GAMES + where + " ORDER BY game_id DESC LIMIT %s", args).fetchall()
            if not rows:
                return
            yield rows
            before = rows[-1]["game_id"]

    def latest_game_id(self) -> int:
        """在实验写锁内读取最近已提交的主键，空库返回零。"""
        with self._connection.cursor(row_factory=dict_row) as cursor:
            return cursor.execute("SELECT coalesce(max(game_id), 0) AS latest FROM games").fetchone()["latest"]


@contextmanager
def open_database(experiment: LockedExperiment, *, create: bool = False,
                  restore: Path | None = None) -> Iterator[GameStore]:
    """在实验写锁内启停 postgresql/，返回在本上下文有效的棋谱接口。

    create 只允许在空位置初始化。restore 仅向全新目录单事务恢复可信 pg_dump，
    与 create 互斥。续训遇缺库、坏库或身份不符抛错。
    """
    data = experiment.root / "postgresql"
    if restore is not None:
        if create or data.exists() or not restore.is_file():
            raise ValueError("恢复需要有效的备份和全新的数据库目录")
        create = True
    if data.is_symlink():
        raise ValueError(f"数据库目录须属于本实验：{data}")
    if not (data / "PG_VERSION").is_file() and not create:
        raise FileNotFoundError(f"缺少原 PostgreSQL 数据库或目录不完整：{data}")
    command = [sys.executable, "-m", "xiaqi.database.server", str(data), "new" if create else "resume"]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
        pass_fds=(experiment.writer_fd,),
    ) as server:
        try:
            socket = server.stdout.readline().strip()
            if not socket:
                raise RuntimeError(f"启动实验数据库 {data} 失败，请查阅 stderr")
            with psycopg.connect(
                host=socket, port=5432, dbname="postgres", user="xiaqi", autocommit=True, row_factory=dict_row
            ) as conn:
                identity_path = experiment.root / "experiment.json"
                identity = (
                    json.loads(identity_path.read_bytes())
                    if identity_path.exists()
                    else {"experiment_id": "-", "config_hash": "-"}
                )
                try:
                    if restore is not None:
                        subprocess.run(["pg_restore", "--single-transaction", "--no-owner", "--no-acl",
                                        "--dbname", conn.info.dsn, str(restore)], check=True, timeout=1200)
                    elif (
                        create
                        and conn.execute(
                            "SELECT NOT EXISTS (SELECT FROM pg_tables WHERE schemaname = 'public') AS empty"
                        ).fetchone()["empty"]
                    ):
                        with conn.transaction():
                            conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
                            conn.execute(
                                "INSERT INTO experiment VALUES(true,3,%s,%s)",
                                (identity["experiment_id"], identity["config_hash"]),
                            )
                    if (
                        conn.execute(
                            "SELECT experiment_id, config_hash FROM experiment WHERE format=3"
                        ).fetchone()
                        != identity
                    ):
                        raise RuntimeError("数据库与实验身份或配置不匹配")
                    conn.execute("SET statement_timeout='30s'")
                    conn.execute(SELECT_GAMES + " LIMIT 0")
                    conn.execute("SELECT round_id, opening, collection_id FROM games LIMIT 0")
                    conn.execute(
                        "SELECT model_version, model_step, target, selected, mixed, skipped FROM rounds LIMIT 0"
                    )
                    conn.execute("SELECT round_id, collection_id FROM collections LIMIT 0")
                except psycopg.Error as exc:
                    raise RuntimeError(f"实验库 {data} 棋谱表初始化或校验失败：{exc}") from exc
                yield GameStore(conn)
        finally:
            server.stdin.close()
            code = server.wait()
        if code:
            raise RuntimeError(f"实验数据库 {data} 关闭失败，退出码 {code}")
