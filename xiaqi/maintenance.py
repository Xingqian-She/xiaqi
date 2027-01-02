"""离线核查、显式恢复与权重导出，和调度器共用独占锁。"""

from dataclasses import asdict
from typing import TYPE_CHECKING

from .engine.client import open_engine, result
from .experiment.checkpoints import STATE, Snapshot, latest, load, publish
from .experiment.config import RunConfig
from .experiment.files import locked_experiment, read_config
from .runtime.position import locate

if TYPE_CHECKING:
    from .database.store import GameStore


def verify_progress(store: "GameStore", cfg: RunConfig, info: Snapshot) -> None:
    """核对训练水位与同版采集任务，报告混合计划接续位置。调用方持有实验锁和空闲连接。"""
    ahead = store.validate_progress(info.game_id, info.model_step)
    print(f"数据库最新 game_id={store.latest_game_id()}，高于恢复步的棋谱 {ahead} 盘，将保留")
    position = locate(store.find_round, cfg, info.state)
    print(f"计划内累计 {info.plan_steps} 步，{position.description}")


async def maintain(command: str, name: str, snapshot: str | None = None, verify: bool = False) -> None:
    """inspect 不需要有效索引。recover 仅接受指定的实验内完整文件，保留其他候选。"""
    with locked_experiment(name) as exp:
        root = exp.root
        if command == "inspect":
            for file in sorted(root.glob("checkpoints/*")) + sorted(root.glob("weights/*.pt")):
                print(file.relative_to(root), file.stat().st_size, "bytes")
            try:
                print("当前恢复点", (root / "checkpoints/latest.json").read_text())
            except (OSError, UnicodeError) as exc:
                print(f"无法读取索引：{exc}")
            return
        cfg = read_config(root, new=False)
        if command == "recover":
            if not snapshot or not STATE.fullmatch(snapshot) or (root / snapshot).resolve() != root / snapshot:
                raise ValueError("请指定 checkpoints 目录内的完整相对文件名 checkpoints/state-....pt")
            info = None
        else:
            info = latest(root, cfg)
            print("恢复点", asdict(info))
            if command == "doctor" and not verify:
                return
        async with open_engine(root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
            if info:
                await load(engine, root, cfg, info, collect=command == "export")
            else:
                payload = result(await engine.request("load_checkpoint", path=snapshot, mode="resume"))
                info = Snapshot.check(root, cfg, payload)
            if command == "export":
                print("导出", result(await engine.request("export_weights"))["path"])
            else:
                from .database.store import open_database

                with open_database(exp) as store:
                    verify_progress(store, cfg, info)
            result(await engine.request("save_and_quit"))
        if command == "recover":
            try:
                old = latest(root, cfg)
                print("之前", old.model_step, old.snapshot_id)
            except RuntimeError as exc:
                print(exc)
            print(f"切换到 {info.model_step} 步 {info.snapshot_id}，下次训练隐藏其后旧曲线")
            publish(root, cfg, info, None)
        print("核验完成")
