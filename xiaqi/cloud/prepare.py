"""云端启动前选择恢复来源，绝不回退或覆盖已有工作目录。"""

import asyncio
import json
import sys
import tarfile
from pathlib import Path

from ..backup.bundle import backups, sha256
from ..backup.transfer import restore
from ..checkpoints import latest
from ..experiment import atomic_write, experiment_root, read_config
from .sync import LIMIT, usage


async def prepare(name: str, package: str, drive: Path = Path("/drive")) -> None:
    """校验挂载和身份。仅首次在空 SSD 上恢复，网盘已有日备份时优先最新一份。"""
    if package != sha256(drive / "SHA256SUMS"):
        raise RuntimeError("挂载与已校验的上传包不一致")
    if usage(drive) >= LIMIT:
        raise RuntimeError("项目网盘目录已占用 40 GB，无法安全发布备份")
    seed, = backups(drive)
    identity = json.loads((drive / "experiment.json").read_bytes())
    recent = backups(drive / "backups")
    newest = recent[0] if recent else seed
    with tarfile.open(newest, mode="r:") as archive:
        index = json.load(archive.extractfile("checkpoints/latest.json"))
    if any(index.get(key) != value for key, value in identity.items()):
        raise RuntimeError("网盘实验与上传包身份不同")
    root = experiment_root(name)
    if not root.exists():
        await restore(name, newest)
    cfg = read_config(root, new=False)
    if cfg.identity != identity or not cfg.archive_on_checkpoint:
        raise RuntimeError("工作盘实验身份不符或未开启定时备份")
    current = latest(root, cfg)
    if current.model_step < index["model_step"] or (
        current.model_step == index["model_step"] and current.model_version != index["model_version"]
    ):
        raise RuntimeError("网盘恢复点较新或同一步权重不同，拒绝覆盖，请检查工作盘")
    marker = root / ".upload-id"
    if marker.exists() and marker.read_text().strip() != package:
        raise RuntimeError("已有工作目录来自另一个上传包")
    atomic_write(marker, package.encode())


if __name__ == "__main__":
    asyncio.run(prepare(sys.argv[1], sys.argv[2]))
