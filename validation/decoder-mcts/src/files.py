"""实验内文件、校验和与串行 C++ 推理进程。"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
BINARY = HERE / "build/decoder_probe"
INPUTS = HERE / "inputs/model-a"
Row = dict[str, Any]


def require(condition: bool, message: str) -> None:
    """拒绝不符合协议的数据，优化模式也不能跳过。"""
    if not condition:
        raise ValueError(message)


def name_of(value: str) -> str:
    """输入清单只能是单个非隐藏目录名。"""
    require(re.fullmatch(r"[\w-][\w.-]*", value) is not None, f"输入名无效 {value!r}")
    return value


def encode(obj: Any) -> str:
    """稳定的紧凑 JSON，拒绝 NaN 和无穷。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path: Path) -> str:
    """流式 SHA256 摘要。"""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path: Path, obj: Any) -> None:
    """同目录写完并刷新后原子替换单个 JSON 或文本。"""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        pending = Path(f.name)
        try:
            f.write(obj if isinstance(obj, str) else encode(obj) + "\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def read(path: Path) -> Any:
    """读取一个 JSON 文件。"""
    return json.loads(path.read_bytes())


def lines(path: Path) -> Iterator[Row]:
    """流式读取逐行证据，损坏时指明文件与行号。"""
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{i} {error}") from error


def verify_files(root: Path, files: dict[str, str]) -> None:
    """核实所有相对路径与摘要。缺项、越界或替换都停止。"""
    for name, expected in files.items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and path.is_file()
            and not path.is_symlink()
            and digest(path) == expected,
            f"文件缺失或摘要不符 {path}",
        )


class Probe:
    """独占一个同步工作进程。每次请求恰收一行，失败时保留命令和棋局上下文。"""

    def __enter__(self) -> "Probe":
        self.proc = subprocess.Popen(
            [BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"
        )
        return self

    def __exit__(self, kind, *_: Any) -> None:
        self.proc.stdin.close()
        self.proc.stdout.close()
        status = self.proc.wait()
        if kind is None and status:
            raise RuntimeError(f"decoder_probe 退出码 {status}")

    def __call__(self, op: str, **kw: Any) -> Any:
        """同步提交借用的数据，返回自有结果。模型只在 load 时换版。"""
        self.proc.stdin.write(encode(dict(op=op, **kw)) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"decoder_probe 在 {op} 中断，退出码 {self.proc.poll()}")
        reply = json.loads(line)
        if "error" in reply:
            raise ValueError(f"{op} game_id={kw.get('game', {}).get('game_id')} {reply['error']}")
        return reply["result"]

    def load(self, root: Path, source: Row, steps: list[int]) -> None:
        """最多常驻两个已校验的纯权重。"""
        steps = sorted(set(steps))
        files = [
            dict(path=str(root / f"{n}.pt"), model_step=n, identity=source["archives"][str(n)]) for n in steps
        ]
        self("load", steps=steps, files=files)
