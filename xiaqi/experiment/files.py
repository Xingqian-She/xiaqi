"""独占实验目录，在写锁内安装或重读配置与实验身份。"""

import json
import os
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_CONFIG, RunConfig, parse_config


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
