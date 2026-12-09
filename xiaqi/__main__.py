"""从仓库根目录运行 python -m xiaqi new/resume。"""

import argparse
import asyncio
import sys
from pathlib import Path

from .run import run_experiment


def main() -> int:
    """解析训练启动命令。正常保存退出返回零，输入、数据库或引擎失败返回非零。"""
    parser = argparse.ArgumentParser(description="9×9 MuZero 只训练调度器")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="新建第 0 步检查点并尝试训练")
    resume = commands.add_parser("resume", help="从实验原库和最新完整档续训")
    for cmd in (new, resume):
        cmd.add_argument("name", metavar="NAME")
        cmd.add_argument("--steps", type=int, help="本次新增的更新数")
    new.add_argument("--config", type=Path, help="新实验采用的 TOML")
    resume.add_argument("--checkpoint", type=Path, help="显式选择本实验的最新档")
    args = parser.parse_args()
    try:
        asyncio.run(run_experiment(args.name, new=args.command == "new",
                                   config_file=getattr(args, "config", None),
                                   checkpoint=getattr(args, "checkpoint", None), steps=args.steps))
    except Exception as exc:
        print(f"xiaqi：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
