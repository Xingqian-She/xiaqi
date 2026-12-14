"""离线核查、显式恢复与权重导出，和调度器共用独占锁。"""

from dataclasses import asdict

from .checkpoints import STATE, Snapshot, latest, load, publish
from .database import GameStore, open_database
from .engine_client import open_engine, result
from .experiment import LockedExperiment, RunConfig, locked_experiment, read_config


def verify_progress(store: GameStore, info: Snapshot) -> None:
    """核对训练水位与待更新轮次，并报告混合轮缺口。调用方持有实验锁和空闲连接。"""
    ahead = store.validate_progress(info.game_id, info.round_id, info.model_step)
    print(f"数据库最新 game_id={store.latest_game_id()}，高于恢复步的棋谱 {ahead} 盘，将保留")
    turn = store.find_round(info.model_version)
    if turn:
        print(f"第 {turn.id} 轮已采 {turn.target - len(turn.missing)}/{turn.target} 盘，待补 {len(turn.missing)} 盘")


async def verify_experiment(exp: LockedExperiment, cfg: RunConfig, store: GameStore) -> Snapshot:
    """在同一把写锁下实际加载索引选定的完整状态并核对已开库的进度，失败不换档。"""
    info = latest(exp.root, cfg)
    async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
        await load(engine, exp.root, cfg, info, collect=False)
        verify_progress(store, info)
        result(await engine.request("save_and_quit"))
    return info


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
            if command == "doctor":
                with open_database(exp) as store:
                    await verify_experiment(exp, cfg, store)
                print("核验完成")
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
                with open_database(exp) as store:
                    verify_progress(store, info)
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
