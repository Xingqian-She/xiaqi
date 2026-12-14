"""后台训练容器入口。训练和同步只共享已发布的工作盘文件。"""

import asyncio
import json
import sys
from pathlib import Path
from time import time

from ..backup.bundle import backups
from ..events import warn
from ..experiment import atomic_write, experiment_root, read_config
from ..run import run_experiment


def training_seconds(until: int, now: float) -> float:
    """按持久化的租期截止 Unix 秒数计算本次训练剩余时长。最后一小时仅供收尾。"""
    return max(0., until - 3600 - now)


async def _sync(root: Path, deadline: int, verify: bool) -> int:
    args = [sys.executable, "-m", "xiaqi.cloud.sync", str(root)]
    proc = await asyncio.create_subprocess_exec(*args, *(["--verify"] if verify else []), start_new_session=True)
    try:
        return await asyncio.wait_for(proc.wait(), timeout=max(1, min(1800, deadline - time())))
    except (TimeoutError, asyncio.CancelledError) as exc:
        if proc.returncode is None:
            proc.kill()
        if isinstance(exc, asyncio.CancelledError):
            raise
        warn("同步进程超时，将从工作盘补传")
        return 1


async def _monitor(root: Path, until: int, finished: asyncio.Event) -> int:
    # 一分钟轮询，断网、断连或网盘卡住时不阻塞提交。收尾优先重验最后两份备份。
    deadline = until - 120
    status = root / "cloud-status.json"
    final_verified = False
    while time() < deadline:
        final = finished.is_set()
        try:
            code = await _sync(root, deadline, final and not final_verified)
        except OSError as exc:
            warn(f"启动同步失败 {exc}")
            code = 1
        if final and code != 1:
            final_verified = True
        local = [p.name for p in backups(root / "backups")[:2]]
        if final and not local:
            warn("没有本次可发布的工作盘备份，请检查训练日志")
            return 1
        report = {"time": time(), "until": until, "final": final, "sync": code, "backups": local}
        atomic_write(status, json.dumps(report).encode())
        if final:
            if code == 0:
                print("最新工作盘备份与权重已同步。", flush=True)
                return 0
            await asyncio.sleep(min(60, max(0., deadline - time())))
        elif not finished.is_set():
            try:
                await asyncio.wait_for(finished.wait(), timeout=60)
            except TimeoutError:
                pass
    warn(f"租期即将结束，网盘未全部确认。请在释放前检查 {root} 及 {status}，SSD 文件仍在本机。")
    return 1


async def run(name: str, until: int) -> int:
    """运行限时混合续训。训练故障仍尝试同步已确认文件，故障或超时退出非零。"""
    root = experiment_root(name)
    if not read_config(root, new=False).archive_on_checkpoint:
        raise ValueError("云端任务需要 run.archive_on_checkpoint=true")
    finished = asyncio.Event()
    monitor = asyncio.create_task(_monitor(root, until, finished))
    try:
        duration = training_seconds(until, time())
        if duration:
            print(f"剩余混合训练 {duration/3600:.2f} 小时，预留 1 小时收尾", flush=True)
            await run_experiment(name, new=False, mode="mixed", duration=duration)
        elif not backups(root / "backups"):
            raise RuntimeError("已进入收尾时段，无可同步的新备份")
    finally:
        finished.set()
        code = await monitor
    return code


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(sys.argv[1], int(sys.argv[2]))))
