"""单写入者发布恢复点。只有 latest.json 选择训练状态，weights 从不参与选档。"""

import asyncio
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .engine_client import EngineClient, Message, result
from .events import warn
from .experiment import RunConfig, atomic_write, sync_directory

STATE = re.compile(r"checkpoints/state-([0-9]{6,})-[0-9a-f]{32}\.pt")


@dataclass(frozen=True)
class Snapshot:
    """由 C++ 已验证的完整文件身份。路径相对实验根，game_id 是最后训练所见的棋谱水位。"""

    path: str
    model_step: int
    model_version: str
    snapshot_id: str
    experiment_id: str
    config_hash: str
    game_id: int
    round_id: int
    remaining: int

    @classmethod
    def check(cls, root: Path, config: RunConfig, data: Message) -> "Snapshot":
        """验证文件位置、身份与调度字段。二进制段由引擎在发布前和续训时校验。"""
        if data.get("weights_only") or any(data.get(k) != v for k, v in config.identity.items()):
            raise ValueError("恢复点不是本实验的完整训练状态")
        info = cls(**{key: data[key] for key in cls.__annotations__})
        match = STATE.fullmatch(info.path)
        path = root / info.path
        if not match or int(match[1]) != info.model_step or path.resolve() != path or not path.is_file():
            raise ValueError(f"恢复点路径、文件或步数异常：{path}")
        for token in (info.snapshot_id, info.model_version):
            if not re.fullmatch("[0-9a-f]{32}", token):
                raise ValueError("快照或模型身份异常")
        if (
            any(
                type(i) is not int or i < 0
                for i in (info.model_step, info.game_id, info.round_id, info.remaining)
            )
            or info.remaining >= config.train_steps_per_round
            or bool(info.round_id) != bool(info.remaining)
        ):
            raise ValueError("恢复点进度异常")
        return info


def latest(root: Path, config: RunConfig) -> Snapshot:
    """只读唯一入口，损坏时禁止扫描历史文件自动回退。"""
    path = root / "checkpoints/latest.json"
    try:
        if path.resolve() != path:
            raise ValueError("索引越界")
        return Snapshot.check(root, config, json.loads(path.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"恢复索引 {path} 异常：{exc}。请用 inspect 检查后显式 recover") from exc


def publish(root: Path, config: RunConfig, info: Snapshot, previous: Snapshot | None) -> None:
    """在已验证候选落盘后发布索引。只回收已知的上一份自动管理文件。"""
    Snapshot.check(root, config, asdict(info))
    folder = root / "checkpoints"
    sync_directory(folder)
    atomic_write(folder / "latest.json", json.dumps(asdict(info), sort_keys=True).encode())
    if latest(root, config) != info:
        raise RuntimeError("发布后索引核对失败，请检查磁盘")
    if previous and previous.path != info.path:
        try:
            (root / previous.path).unlink(missing_ok=True)
        except OSError as exc:
            warn(f"已发布恢复点，旧文件未清理：{exc}")


async def load(engine: EngineClient, root: Path, config: RunConfig, info: Snapshot, *, collect: bool) -> None:
    """将磁盘快照与唯一索引逐字段比对。只采棋可跳过训练段反序列化。"""
    payload = result(
        await engine.request(
            "load_checkpoint",
            mode="weights" if collect else "resume",
            path=info.path,
            snapshot_id=info.snapshot_id,
        )
    )
    if Snapshot.check(root, config, payload) != info:
        raise RuntimeError("文件内容与恢复索引不匹配")


def check_space(root: Path, config: RunConfig, current: Snapshot | None, *, archive: bool = False) -> None:
    """以现有档估计下一次完整写入，保留 512 MiB。可选归档不能抢占完整保存的余量。"""
    if current is None:
        return
    size = (root / current.path).stat().st_size
    copies = 4 if config.engine_settings["optimizer"].get("amsgrad") else 3
    weights = size if not current.model_step else size // copies
    required = (size if current.model_step else weights * copies) + (512 << 20)
    if archive:
        required += weights
    if shutil.disk_usage(root).free < required:
        raise RuntimeError(f"磁盘余量不足，至少需 {required / 2**30:.2f} GiB，请归档历史权重")


class Saves:
    """同一事件循环串行保存。成功的引擎回执和索引发布分别重试，退出后不再发命令。"""

    def __init__(
        self, root: Path, config: RunConfig, engine: EngineClient, current: Snapshot | None, unattended: bool
    ) -> None:
        self.root, self.config, self.engine = root, config, engine
        self.current = current
        self.interactive = not unattended and sys.stdin.isatty()
        self.failed = False
        self.closed = False

    async def save(
        self,
        *,
        quit: bool = False,
        expected_step: int = 0,
        expected_version: str | None = None,
        progress: dict[str, int] | None = None,
    ) -> Message:
        """核对最后一步的版本和已交给引擎的进度，发布后返回回执。只读退出不发布。"""
        command = "save_and_quit" if quit else "save"
        candidate = None
        attempt = 0
        while True:
            try:
                if candidate is None:
                    reply = await self.engine.request(command)
                    if reply.get("error", {}).get("code") == "save_failed":
                        raise OSError(reply["error"]["message"])
                    candidate = result(reply)
                    self.closed = quit
                if candidate.get("model_step") != expected_step or (
                    expected_version
                    and "path" in candidate
                    and candidate.get("model_version") != expected_version
                ):
                    raise RuntimeError(f"保存回执与最后已确认的更新不符，拒绝发布：{candidate}")
                if progress and any(candidate.get(k) != v for k, v in progress.items()):
                    raise RuntimeError(f"保存回执的棋谱水位或剩余更新与已完成步不符，拒绝发布：{candidate}")
                if "path" not in candidate and not (
                    quit
                    and self.current
                    and self.current.model_step == expected_step
                    and self.current.model_version == expected_version
                    and candidate.get("saved") is False
                ):
                    raise RuntimeError(f"保存回执缺少路径：{candidate}")
                if "path" in candidate:
                    info = Snapshot.check(self.root, self.config, candidate)
                    if self.current != info:
                        publish(self.root, self.config, info, self.current)
                        self.current = info
                return candidate
            except OSError as exc:
                previous = self.current.path if self.current else "尚无"
                message = f"{command} 保存失败：{exc}。最近已确认恢复点：{previous}。候选：{candidate}"
                if attempt < 2:
                    warn(message)
                    await asyncio.sleep((1, 3)[attempt])
                    attempt += 1
                    continue
                if self.interactive:
                    warn(message + "。修复后按回车重试。")
                    if await asyncio.to_thread(sys.stdin.readline):
                        continue
                self.failed = True
                raise RuntimeError(message) from exc
            except Exception:
                self.failed = True
                raise
