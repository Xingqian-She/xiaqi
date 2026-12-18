"""容器和宿主机共享的 CLI 定义。导入时仅依赖标准库。"""

import argparse
from pathlib import Path

from .schedule import duration_seconds


def parser(*, host: bool = False) -> argparse.ArgumentParser:
    """构造业务参数，启动器可在此基础上添加构建和只读服务命令。"""
    cli = argparse.ArgumentParser(description="Xiaqi 9×9 围棋自对弈与训练")
    if host:
        cli.add_argument("--build", action="store_true", help="在子命令前显式重建开发镜像")
    commands = cli.add_subparsers(dest="command", required=True)
    for op, help_text in (("new", "创建实验并运行，可选只初始化"), ("resume", "从该实验的最新完整状态继续")):
        run = commands.add_parser(op, allow_abbrev=False, help=help_text)
        run.add_argument("name", help="runs 下的单个实验目录名")
        run.add_argument("--mode", choices=["train", "collect", "mixed"])
        run.add_argument("--steps", type=int, help="本次新增完整更新数")
        run.add_argument("--games", type=int, help="只采棋的本次提交数")
        run.add_argument("--show-games", type=int, help="每轮抽样数，0 关闭")
        run.add_argument("--duration", type=duration_seconds, help="例如 8.5h、30m、90s，数量和时间先到者结束")
        if op == "new":
            run.add_argument("--config", type=Path, help="TOML 配置文件，默认使用首训模板")
            run.add_argument(
                "--init-only", action="store_true", help="初始化第 0 步，不能与本次任务参数同时使用"
            )
    package = commands.add_parser("pack", help="核验并打包实验到 dist/，用于云端续训")
    package.add_argument("name")
    restore = commands.add_parser("restore", help="从可信备份恢复至新实验目录")
    restore.add_argument("name")
    restore.add_argument("--from", dest="source", type=Path, required=True, help="backup-*.tar 的路径")
    maintenance = {
        "doctor": "检查实验索引" + ("，省略实验名时检查容器与 GPU" if host else ""),
        "inspect": "列出实验的恢复候选和归档",
        "recover": "核验指定的完整文件并切换恢复索引",
        "export": "导出当前权重供评估或收藏",
    }
    for op, help_text in maintenance.items():
        sub = commands.add_parser(op, help=help_text)
        sub.add_argument("name", nargs="?" if host and op == "doctor" else None)
        if op == "doctor":
            sub.add_argument("--verify", action="store_true", help="加载完整状态并核对棋谱库")
        if op == "recover":
            sub.add_argument("--snapshot", required=True, help="相对实验根目录的 checkpoints/state-....pt")
    if host:
        commands.add_parser("prepare", help="构建镜像及全部 Release 目标")
        commands.add_parser("test", help="增量构建，执行 CTest")
        for op, port in (("viewer", 8000), ("tensorboard", 6006)):
            service = commands.add_parser(op, help=f"启动本机查看服务，默认端口 {port}")
            service.add_argument("name")
            service.add_argument("--port", type=int, default=port)
    return cli
