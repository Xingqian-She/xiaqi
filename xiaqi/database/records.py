"""棋谱和批次的值类型，可以不连接数据库独立构造。"""

from dataclasses import dataclass
from typing import Literal, TypedDict

from ..plan import StageKey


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
    """调度器交付的完整棋谱。开局序号属于整批，collection_id 只标记本次请求。"""

    round_id: int
    collection_id: int
    opening: int


class CommittedGame(Game):
    """已提交棋谱，比输入行多一个数据库分配的正整数主键。"""

    game_id: int


@dataclass(frozen=True)
class Round:
    """一批采棋的数据库快照。key 为空表示独立采棋，否则 batch 是该位置同版的批号（从 1 开始）。

    missing 是本批尚未提交的开局序号，升序且可不连续。moves 是已提交棋谱的实走手数总和。
    """

    id: int
    version: str
    step: int
    target: int
    selected: list[int]
    missing: list[int]
    board_size: int
    key: StageKey | None
    batch: int
    moves: int = 0
