"""仅在实验写锁内生成恢复包。发布文件名带整包 SHA-256，便于离线复制核验。"""

import hashlib
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from time import time_ns

from ..checkpoints import STATE, Snapshot
from ..experiment import sync_directory

BACKUP = re.compile(r"backup-\d{19,}-step-\d+-([a-f0-9]{64})\.tar")
DATABASE = "database.dump"
REQUIRED = {"experiment.json", "config.toml", "checkpoints/latest.json", DATABASE}
OPTIONAL = {"events.jsonl", "resignation.jsonl", "weights/step-000000.pt"}


def sha256(path: Path) -> str:
    """流式校验普通文件，禁止通过符号链接读取其他文件。"""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"需要普通文件 {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backups(folder: Path) -> list[Path]:
    """按生成时间由新到旧列出受管理的独立恢复包，不包含在途文件。"""
    if folder.is_symlink():
        raise ValueError(f"备份目录不能是链接 {folder}")
    return sorted((p for p in folder.glob("backup-*.tar") if BACKUP.fullmatch(p.name)
                   and p.is_file() and not p.is_symlink()), reverse=True)


def _include(root: Path, snapshot: Snapshot, seed: bool) -> Iterator[Path]:
    for name in sorted(REQUIRED - {DATABASE} | {snapshot.path}):
        yield root / name
    for name in sorted(OPTIONAL):
        if (seed or not name.startswith("weights/")) and (root / name).is_file():
            yield root / name
    for folder in ("tensorboard", "viewer"):
        for path in sorted((root / folder).glob("*")):
            if path.is_file() and not path.name.startswith(".pending-"):
                yield path


def write_bundle(root: Path, snapshot: Snapshot, dump: Callable[[Path], None], *,
                 destination: Path | None = None) -> Path:
    """流式写入已发布的状态、独立库快照和诊断，再校验、原子发布。默认只留最近两份。

    destination 仅用于新迁移目录，额外保留第零步权重。调用期间不得发布下一个模型版本。
    pg_dump 可与逐盘提交并行，导出时间点之后的完局留到下一份。写入失败保留旧包。
    """
    folder = destination if destination is not None else root / "backups"
    folder.mkdir(exist_ok=True)
    if folder.is_symlink():
        raise ValueError("备份目录不能是链接")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".packing-") as tmp:
        database = Path(tmp) / DATABASE
        dump(database)
        pending = Path(tmp) / "pending.tar"
        digest = hashlib.sha256()
        with pending.open("xb") as output:
            class Sink:
                def write(self, data: bytes) -> int:
                    digest.update(data)
                    return output.write(data)

            with tarfile.open(mode="w|", fileobj=Sink(), bufsize=4 << 20, copybufsize=4 << 20) as archive:
                archive.add(database, DATABASE)
                for path in _include(root, snapshot, destination is not None):
                    if path.resolve() != path or not path.is_file():
                        raise ValueError(f"不安全的实验文件 {path}")
                    archive.add(path, path.relative_to(root).as_posix(), recursive=False)
            output.flush()
            os.fsync(output.fileno())
        if sha256(pending) != digest.hexdigest():
            raise OSError("写入恢复包后回读校验失败")
        target = folder / f"backup-{time_ns()}-step-{snapshot.model_step:06}-{digest.hexdigest()}.tar"
        os.replace(pending, target)
        sync_directory(folder)
    if destination is None:
        for old in backups(folder)[2:]:
            old.unlink()
    return target


def unpack(source: Path, root: Path) -> Path:
    """仅向持锁的空实验目录解出已校验的可信备份，拒绝重名、目录穿越、硬链接和符号链接。"""
    match = BACKUP.fullmatch(source.name)
    if not match or sha256(source) != match[1]:
        raise ValueError("备份文件名或 SHA-256 不符")
    seen = set()
    with tarfile.open(source, mode="r:") as archive:
        for member in archive:
            name = member.name
            path = root / name
            valid = name in REQUIRED | OPTIONAL or STATE.fullmatch(name) or (
                path.parent in (root / "viewer", root / "tensorboard") and not path.name.startswith(".pending-")
            )
            if (not valid or not member.isfile() or name in seen or "\\" in name or path.resolve() != path
                    or not path.is_relative_to(root) or path.relative_to(root).as_posix() != name):
                raise ValueError(f"非法恢复包条目 {name}")
            seen.add(name)
            path.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as data, path.open("xb") as output:
                while block := data.read(4 << 20):
                    output.write(block)
    if REQUIRED - seen or sum(bool(STATE.fullmatch(name)) for name in seen) != 1:
        raise ValueError("恢复包缺少唯一完整快照、配置、身份、数据库或索引")
    return root / DATABASE
