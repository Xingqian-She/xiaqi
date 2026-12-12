"""实验写锁、原配置与正式检查点的选择。"""

import os
import re
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path(__file__).with_name("configs") / "first_train.toml"
STEP_FILE = re.compile(r"step-([0-9]+)\.pt")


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


@dataclass(frozen=True)
class RunConfig:
    """引擎配置按原值传入 C++。steps 计本次更新，save_interval 按全局步数计。"""

    engine_settings: dict[str, Any]
    steps: int
    save_interval: int
    page_size: int
    mode: str = "train"
    games_per_round: int = 160
    train_steps_per_round: int = 6


def read_config(root: Path, *, new: bool, source: Path | None = None) -> RunConfig:
    """锁内读取原 TOML；新实验可原子安装选定的 TOML。已有配置不允许被启动参数覆盖。"""
    path = root / "config.toml"
    if source is not None and (not new or (path.exists() and path.resolve() != source.resolve())):
        raise ValueError(f"已有实验使用原配置 {path}")
    install = new and not path.exists()
    source = (source or DEFAULT_CONFIG) if install else path
    data = source.read_bytes()
    try:
        document = tomllib.loads(data.decode("utf-8"))
        run = document.pop("run")
        values = [run[k] for k in ("steps", "save_interval", "page_size")]
        if any(type(v) is not int or v <= 0 for v in values):
            raise ValueError("steps、save_interval 和 page_size 须为正整数")
        for section in ("engine", "pool", "training", "model", "optimizer"):
            if not isinstance(document[section], dict):
                raise ValueError(f"缺少配置段 {section}")
        mode = run.get("mode", "train")
        games = run.get("games_per_round", 160)
        updates = run.get("train_steps_per_round", 6)
        if mode not in ("train", "mixed", "collect") or any(type(v) is not int or v <= 0 for v in (games, updates)):
            raise ValueError("无效的运行模式或每轮局数、更新数")
        config = RunConfig(document, *values, mode, games, updates)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"配置 {source} 无效：{exc}") from exc
    if install:
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.replace(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)
    return config


def select_checkpoint(root: Path, *, new: bool, explicit: Path | None = None) -> tuple[Path, int] | None:
    """锁内按数字步数选正式文件，返回实验相对路径及文件名步数。新建且无正式档返回 None。

    已有正式档不能 new。显式路径以实验根为基准，须属于本实验且不能落后于最新步。
    """
    directory = (root / "checkpoints").resolve()
    if not directory.is_relative_to(root):
        raise ValueError(f"检查点目录越出实验 {root}：{directory}")
    candidates = []
    if directory.exists():
        for file in directory.iterdir():
            match = STEP_FILE.fullmatch(file.name)
            if match and file.is_file():
                if not file.resolve().is_relative_to(directory):
                    raise ValueError(f"检查点越出实验目录：{file}")
                candidates.append((int(match[1]), file))
    latest = max(candidates, default=None)
    if new:
        if latest:
            raise ValueError(f"已有检查点 {latest[1]}，请使用 resume")
        return None
    if explicit is None:
        if latest is None:
            raise FileNotFoundError(f"缺少正式检查点：{directory}")
        step, file = latest
    else:
        file = (root / explicit).resolve()
        if not file.is_relative_to(directory):
            raise ValueError(f"所选文件 {file} 须位于 {directory}")
        match = STEP_FILE.fullmatch(file.name)
        if not file.is_file() or not match:
            raise ValueError(f"找不到有效的正式检查点：{file}")
        step = int(match[1])
        if latest and step < latest[0]:
            raise ValueError(f"所选 {file} 早于最新步 {latest[0]}（{latest[1]}）")
    return file.relative_to(root), step
