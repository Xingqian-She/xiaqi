"""在一个实验的独占写锁内管理 PostgreSQL 实例和棋谱事务。"""

import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, TypedDict

import psycopg
from psycopg.rows import dict_row
from psycopg.pq import TransactionStatus

from ..experiment import LockedExperiment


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


class CommittedGame(Game):
    """已提交棋谱，比输入行多一个数据库分配的正整数主键。"""

    game_id: int


COLUMNS = tuple(Game.__annotations__)
SELECT_GAMES = "SELECT game_id, " + ", ".join(COLUMNS) + " FROM games"
INSERT_GAME = ("INSERT INTO games (" + ", ".join(COLUMNS) + ") VALUES (" +
               ", ".join(["%s"] * len(COLUMNS)) + ") RETURNING game_id")


class GameStore:
    """借用 open_database 管理的 autocommit 连接；方法在同一调度线程中串行调用。"""

    def __init__(self, connection: psycopg.Connection) -> None:
        if not connection.autocommit:
            raise ValueError("棋谱连接须开启 autocommit，逐盘开始独立事务")
        self._connection = connection

    def append_game(self, game: Game) -> int:
        """提交一盘带元信息的原始棋谱，COMMIT 成功后返回数据库分配的 ID。

        连接或提交异常直接交给调用者，提交结果不明时应以库中实际行核对。
        """
        values = tuple(game[name] for name in COLUMNS)
        if self._connection.info.transaction_status != TransactionStatus.IDLE:
            raise RuntimeError("逐盘提交须在外层事务之外调用")
        with self._connection.transaction(), self._connection.cursor(row_factory=dict_row) as cursor:
            row = cursor.execute(INSERT_GAME, values).fetchone()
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
def open_database(experiment: LockedExperiment, *, create: bool = False) -> Iterator[GameStore]:
    """在实验写锁内启停 postgresql/，返回在本上下文有效的棋谱接口。

    create 只允许在空位置初始化；已存在的库核对 games 字段后打开。续训遇缺库或坏库抛错。
    """
    data = experiment.root / "postgresql"
    if data.is_symlink():
        raise ValueError(f"数据库目录须属于本实验：{data}")
    if not (data / "PG_VERSION").is_file() and not create:
        raise FileNotFoundError(f"缺少原 PostgreSQL 数据库或目录不完整：{data}")
    command = [sys.executable, "-m", "xiaqi.database.server", str(data), "new" if create else "resume"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          start_new_session=True, pass_fds=(experiment.writer_fd,)) as server:
        try:
            socket = server.stdout.readline().strip()
            if not socket:
                raise RuntimeError(f"启动实验数据库 {data} 失败，请查阅 stderr")
            with psycopg.connect(host=socket, port=5432, dbname="postgres", user="xiaqi",
                                 autocommit=True, row_factory=dict_row) as conn:
                try:
                    if create and conn.execute(
                        "SELECT NOT EXISTS (SELECT FROM pg_tables WHERE schemaname = 'public') AS empty"
                    ).fetchone()["empty"]:
                        conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
                    conn.execute(SELECT_GAMES + " LIMIT 0")
                except psycopg.Error as exc:
                    raise RuntimeError(f"实验库 {data} 棋谱表初始化或校验失败：{exc}") from exc
                yield GameStore(conn)
        finally:
            server.stdin.close()
            code = server.wait()
        if code:
            raise RuntimeError(f"实验数据库 {data} 关闭失败，退出码 {code}")
