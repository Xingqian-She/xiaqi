"""独立进程同步本实验已发布的备份和权重。任何网盘 I/O 都不在训练进程执行。"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from ..backup.bundle import BACKUP, backups, sha256
from ..events import warn
from ..experiment import atomic_write

LIMIT = 40_000_000_000
WEIGHT = re.compile(r"step-\d{6,}(-[a-f0-9]{32})?\.pt")
PART = ".xiaqi-upload.part"


def usage(folder: Path) -> int:
    """计算网盘项目内全部普通文件的逻辑字节数，包括初始包和临时文件。目录异常时停止上传。"""
    def failed(error: OSError) -> None:
        raise error

    total = 0
    for base, dirs, files in os.walk(folder, onerror=failed):
        for name in dirs + files:
            path = Path(base) / name
            if path.is_symlink():
                raise ValueError(f"网盘项目目录含链接 {path}")
        total += sum((Path(base) / name).stat().st_size for name in files)
    return total


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _publish(source: Path, target: Path, cache: dict, reserve: int, limit: int) -> None:
    root = target.parent.parent
    folder = target.parent
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or target.is_symlink():
        raise ValueError(f"不能写入链接 {target}")
    key = str(target.relative_to(root))
    stamp = _stamp(source)
    if target.is_file() and cache.get(key) == [stamp, _stamp(target)]:
        return
    match = BACKUP.fullmatch(source.name)
    expected = match[1] if match else sha256(source)
    if target.is_file() and sha256(target) == expected:
        cache[key] = [stamp, _stamp(target)]
        return
    if target.exists() and not match:
        raise ValueError(f"已有同名不同内容权重，不覆盖 {target}")
    tmp = folder / PART
    if tmp.is_symlink():
        raise ValueError(f"临时路径异常 {tmp}")
    tmp.unlink(missing_ok=True)
    available = min(limit - usage(root), shutil.disk_usage(root).free)
    if available < stamp[0] + reserve:
        raise OSError(f"项目额度或网盘余量不足，剩余 {available} B，需要 {stamp[0] + reserve} B")
    try:
        with source.open("rb") as inp, tmp.open("xb") as out:
            shutil.copyfileobj(inp, out, 4 << 20)
            out.flush()
            os.fsync(out.fileno())
        if sha256(tmp) != expected or stamp != _stamp(source):
            raise OSError(f"同步后校验失败 {source.name}")
        os.replace(tmp, target)
        cache[key] = [stamp, _stamp(target)]
        print(f"网盘已校验 {key}，{stamp[0]} B", flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def sync_once(root: Path, drive: Path, *, limit: int = LIMIT, verify: bool = False) -> list[str]:
    """单写入者执行一轮同步。完整备份优先，两个新包均核实后才回收旧包。返回待补传项。

    drive 必须为启动时登记的上传目录。每次复制都回读，日常轮询跳过已核实且大小和时间戳
    均未变的文件。verify=True 强制逐一重校验。缺挂载、空间不足或复制失败可重复调用。
    """
    marker = root / ".upload-id"
    if sha256(drive / "SHA256SUMS") != marker.read_text().strip():
        raise RuntimeError("网盘挂载或上传包身份已改变")
    state = root / ".synced.json"
    try:
        cache = {} if verify or not state.is_file() else json.loads(state.read_bytes())
        if not isinstance(cache, dict):
            cache = {}
    except (ValueError, OSError):
        cache = {}
    local = backups(root / "backups")[:2]
    remote = drive / "backups"
    for source in local:
        _publish(source, remote / source.name, cache, 0, limit)
    if len(local) == 2:
        keep = {source.name for source in local}
        for old in backups(remote):
            if old.name not in keep and old.name < min(keep):
                old.unlink()
    # 先为下一份完整包和至少 512 MiB 增长留出额度，初始权重包含在上传包中。
    reserve = max((p.stat().st_size for p in local or backups(drive)), default=0) + (512 << 20)
    pending = []
    for source in sorted((root / "weights").glob("step-*.pt"), reverse=True):
        if not WEIGHT.fullmatch(source.name) or source.name == "step-000000.pt":
            continue
        try:
            _publish(source, drive / "weights" / source.name, cache, reserve, limit)
        except (OSError, ValueError) as exc:
            warn(f"权重暂未同步 {source.name}，{exc}")
            pending.append(source.name)
    atomic_write(state, json.dumps(cache).encode())
    return pending


def main() -> int:
    """仅由云端调度器启动，0 表示已同步，2 表示权重待传，1 表示备份或网盘异常。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        pending = sync_once(args.root, Path("/drive"), verify=args.verify)
        return 2 if pending else 0
    except Exception as exc:
        warn(f"网盘同步未完成，保留 SSD 数据。{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
