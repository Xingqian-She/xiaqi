"""完整采训与固定根测速共用的实验预检。"""

from pathlib import Path

from ..engine.client import Message
from .config import parse_config, validate_engine


async def benchmark_settings(root: Path, source: Path) -> tuple[bytes, Message]:
    """在新实验的写锁内验证全部尺寸，返回读取的原始字节和默认尺寸的生效采棋参数。

    已有配置或引擎拒绝配置时抛 ValueError。由命令核对其余输入，再用这份字节安装身份。
    """
    if (root / "config.toml").exists():
        raise ValueError("请使用新基准实验名")
    original = source.read_bytes()
    preview = parse_config(original, "0" * 32)
    settings = await validate_engine(preview)
    return original, settings["by_size"][str(preview.board_size)]
