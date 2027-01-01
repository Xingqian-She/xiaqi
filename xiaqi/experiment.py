"""实验写锁、配置与实验身份管理。"""

import asyncio
import hashlib
import json
import os
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib

from .engine_client import DEFAULT_ENGINE, Message
from .plan import Plan, Train, parse_plan
from .resignation import check_trial_settings, check_trial_turns

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "first_train.toml"


@dataclass(frozen=True)
class LockedExperiment:
    """本次独占访问的绝对目录与借用的锁描述符，仅在 locked_experiment 上下文内使用。

    调度器将同一描述符传给引擎及关库进程。父进程意外退出时，子进程收尾后才释放写锁。
    """

    root: Path
    writer_fd: int


def experiment_root(name: str, runs: Path | None = None) -> Path:
    """按实验名解析路径，不建目录或取得锁。空名、非单个目录名或越出 runs 时抛 ValueError。"""
    if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"实验名须为单个目录名：{name!r}")
    runs = (runs if runs is not None else Path(os.environ.get("XIAQI_RUNS_DIR", "runs"))).resolve()
    root = (runs / name).resolve()
    if root.parent != runs:
        raise ValueError(f"实验目录越界：{root}")
    return root


@contextmanager
def locked_experiment(name: str, *, new: bool = False, runs: Path | None = None) -> Iterator[LockedExperiment]:
    """按单个目录名取得非阻塞独占写锁，返回目录与写锁，退出时关闭本进程持有的描述符。

    runs 省略时取 XIAQI_RUNS_DIR，默认 runs/。new 允许建立目录，续训要求目录已存在。
    第二个写入者在选档、开库前失败。
    """
    import fcntl

    root = experiment_root(name, runs)
    if new:
        root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise FileNotFoundError(f"缺少实验目录 {root}")
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"实验已有写入者：{root}") from exc
        yield LockedExperiment(root, lock.fileno())


def game_rules(fields: dict[str, Any]) -> dict[str, Any]:
    """从完整棋谱行或引擎的单尺寸生效配置提取同形规则。字段缺失抛 KeyError，不补默认值。"""
    return {key: fields[key] for key in ("board_size", "komi", "max_moves", "ko_rule")}


def selfplay_fields(common: dict[str, Any], board_size: int | None = None) -> dict[str, Any]:
    """读取 TOML 的 selfplay 表，返回所选尺寸的显式字段副本，不展开引擎默认值。

    省略尺寸时用公共 board_size（缺省 9）。分尺寸缓存设置替代公共层的新旧同义项。表结构错误抛 ValueError。
    调用方用已声明的尺寸，池归属、选项名称和取值由引擎预检。
    """
    size = common.get("board_size", 9) if board_size is None else board_size
    fields = common.copy()
    overrides = fields.pop("by_size", {})
    if not isinstance(overrides, dict):
        raise ValueError("selfplay.by_size 必须是表")
    selected = overrides.get(str(size), {})
    if not isinstance(selected, dict):
        raise ValueError(f"selfplay.by_size.{size} 必须是表")
    if "inference_cache" in selected or "use_kv_cache" in selected:
        fields.pop("inference_cache", None)
        fields.pop("use_kv_cache", None)
    fields.update(selected)
    fields["board_size"] = size
    return fields


@dataclass(frozen=True)
class RunConfig:
    """不可变调度参数。步数与显示只控制本次任务，engine_settings 含实验身份。"""

    engine_settings: dict[str, Any]
    steps: int
    checkpoint_interval_seconds: int
    archive_interval_steps: int
    page_size: int
    mode: str
    games_per_task: int
    plan: Plan
    resign_policy: str = "fixed"

    @property
    def board_size(self) -> int:
        """独立采棋未指定 --board-size 时以及引擎默认请求使用的边长。"""
        return self.engine_settings["selfplay"]["board_size"]

    @property
    def selfplay(self) -> dict[str, Any]:
        """默认尺寸的显式字段副本，含该尺寸的覆盖项。运行时以引擎的 status.settings 为准。"""
        return self.selfplay_for(self.board_size)

    def selfplay_for(self, board_size: int) -> dict[str, Any]:
        """返回已声明尺寸的显式自对弈参数副本。省略项沿用引擎默认值，未知尺寸抛 ValueError。"""
        if type(board_size) is not int or board_size not in self.pools:
            raise ValueError(f"board_size 必须是已声明的经验池尺寸，收到 {board_size!r}")
        return selfplay_fields(self.engine_settings["selfplay"], board_size)

    @property
    def pools(self) -> dict[int, dict[str, int]]:
        """引擎预检通过后，按边长查各池的目标与门槛。单池配置只绑定当前采棋尺寸。"""
        if "pool" in self.engine_settings:
            return {self.board_size: self.engine_settings["pool"]}
        return {pool["board_size"]: pool for pool in self.engine_settings["pools"]}

    @property
    def required_windows(self) -> int:
        """单尺寸基准请求的默认池最少起点数。计划运行直接使用引擎的逐池缺口。"""
        return max(self.pools[self.board_size]["min_train_windows"], self.engine_settings["training"]["batch_size"])

    @property
    def identity(self) -> dict[str, str]:
        """实验与数据库共用的身份，调度时长和归档周期不影响训练配置摘要。"""
        engine = self.engine_settings["engine"]
        return {k: engine[k] for k in ("experiment_id", "config_hash")}


async def validate_engine(config: RunConfig) -> Message:
    """预检各池和训练阶段，返回与 status.settings 同形的生效参数。失败抛 ValueError，不分配模型或写盘。"""
    binary = os.environ.get("XIAQI_ENGINE", str(DEFAULT_ENGINE))
    stages = [stage.batches for stage in config.plan.stages if isinstance(stage, Train)]
    proc = await asyncio.create_subprocess_exec(
        binary, "--check", json.dumps(config.engine_settings, allow_nan=False),
        json.dumps(stages, allow_nan=False), start_new_session=True, stdout=asyncio.subprocess.PIPE
    )
    data, _ = await proc.communicate()
    if proc.returncode:
        raise ValueError("引擎配置无效，请检查上方字段诊断")
    settings = json.loads(data)
    if config.resign_policy == "auto_v1":
        check_trial_settings(settings)
    return settings


def sync_directory(directory: Path) -> None:
    """在容器内同步已改名的目录项。失败须报告，切换后的索引不可据此回滚。"""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """同目录写临时文件、刷新并替换。替换后的目录同步错误向调用者报告。"""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(pending, path)
            sync_directory(path.parent)
        finally:
            pending.unlink(missing_ok=True)


def parse_config(data: bytes, experiment_id: str) -> RunConfig:
    """解析 TOML 显式计划，计划、任务盘数、尺寸覆盖项及池配置计入实验身份。

    [pool] 与 [[pools]] 须二选一，结构错误抛 ValueError。池尺寸、容量等由 C++ read_settings 统一校验。
    """
    document = tomllib.loads(data.decode("utf-8"))
    run = document.pop("run", None)
    stages = document.pop("plan", None)
    document.pop("benchmark", None)  # 计时报告不属于引擎参数。
    core = {"engine", "training", "model", "optimizer", "selfplay"}
    if set(document) not in (core | {"pool"}, core | {"pools"}) or not all(
        isinstance(v, list if k == "pools" else dict) for k, v in document.items()
    ):
        raise ValueError("需要 engine/model/optimizer/training/selfplay 及 [pool] 或 [[pools]] 之一")
    if {"experiment_id", "config_hash"} & document["engine"].keys():
        raise ValueError("实验身份由程序管理")
    positive = ("steps", "checkpoint_interval_seconds", "page_size", "games_per_task")
    if isinstance(run, dict):
        run.setdefault("resign_policy", "fixed")
    if not isinstance(run, dict) or set(run) != {*positive, "mode", "archive_interval_steps", "resign_policy"}:
        raise ValueError(f"run 字段不完整或含未知项：{run}")
    if run["resign_policy"] not in ("fixed", "auto_v1"):
        raise ValueError("resign_policy 须为 fixed 或 auto_v1")
    document["selfplay"].setdefault("board_size", 9)
    if any(type(run[k]) is not int or run[k] <= 0 for k in positive):
        raise ValueError(f"{positive} 须为正整数")
    if type(run["archive_interval_steps"]) is not int or run["archive_interval_steps"] < 0:
        raise ValueError("archive_interval_steps 须为非负整数，0 关闭周期归档")
    if run["mode"] not in ("train", "mixed", "collect"):
        raise ValueError("无效的运行模式")
    if run["games_per_task"] > 2**31 - 1:
        raise ValueError("games_per_task 超过引擎整数上限")
    if type(document["selfplay"]["board_size"]) is not int:
        raise ValueError("selfplay.board_size 须为整数")
    sizes = {document["selfplay"]["board_size"]}
    if "pools" in document:
        pools = document["pools"]
        if not pools or any(not isinstance(p, dict) or type(p.get("board_size")) is not int for p in pools):
            raise ValueError("[[pools]] 中的每个池都需要整数 board_size")
        sizes = {p["board_size"] for p in pools}
    plan = parse_plan(stages, sizes)
    if run["resign_policy"] == "auto_v1":
        for size in sizes:
            turns = selfplay_fields(document["selfplay"], size).get("resign_turns")
            if turns is not None:
                check_trial_turns(size, turns)
    stable = [4, document, run["games_per_task"], stages]
    digest = hashlib.sha256(json.dumps(stable, sort_keys=True, allow_nan=False).encode()).hexdigest()
    document["engine"].update(experiment_id=experiment_id, config_hash=digest)
    return RunConfig(document, plan=plan, **run)


def read_config(root: Path, *, new: bool, source: Path | bytes | None = None) -> RunConfig:
    """锁内从文件或已预检的 TOML 字节安装一次配置和身份。续训核对摘要，禁止覆盖。"""
    path, meta = root / "config.toml", root / "experiment.json"
    if source is not None and (not new or path.exists()):
        raise ValueError(f"已有实验使用原配置 {path}")
    install = new and not path.exists()
    if install and (meta.exists() or (root / "postgresql").exists()):
        raise ValueError("实验目录已有元数据或数据库，请使用新名字")
    data = (
        source if isinstance(source, bytes) else ((source or DEFAULT_CONFIG) if install else path).read_bytes()
    )
    try:
        identity = {"experiment_id": uuid.uuid4().hex} if install else json.loads(meta.read_bytes())
        if uuid.UUID(identity["experiment_id"]).hex != identity["experiment_id"]:
            raise ValueError("实验 ID 不合法")
        config = parse_config(data, identity["experiment_id"])
        if not install and identity != config.identity:
            raise ValueError("训练、搜索或计划配置与原实验不符")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"实验配置或身份无效：{exc}") from exc
    if install:
        atomic_write(path, data)
        atomic_write(meta, json.dumps(config.identity).encode())
    return config
