"""容器内实验入口。"""

import asyncio
import sys

from .cli import parser
from .maintenance import maintain
from .run import run_experiment


def main() -> int:
    """安全收尾成功返回 0，核心故障返回 1，参数解析错误返回 2。"""
    args = vars(parser().parse_args())
    command = args.pop("command")
    try:
        if command in ("pack", "restore"):
            from .backup.transfer import pack, restore

            asyncio.run((pack if command == "pack" else restore)(**args))
        elif command in ("new", "resume"):
            source = args.pop("config", None)
            asyncio.run(run_experiment(**args, new=command == "new", config_file=source))
        else:
            asyncio.run(maintain(command, **args))
    except Exception as exc:
        print(f"xiaqi：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
