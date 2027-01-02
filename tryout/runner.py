"""宿主端只依赖标准库。构建容器复用项目库，独立运行容器只得到本次程序与选定的数据。"""

import argparse
import csv
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

ROOT = Path(__file__).resolve().parents[1]

# 名称只关联示例源文件和链接目标。传递依赖由项目的 CMake 目标决定。
EXAMPLES = {
    "go_env": ("src/go_env/example.cpp", "go_env"),
    "game_record": ("src/game_record/example.cpp", "game_record"),
    "game_replay": ("src/game_replay/example.cpp", "game_replay"),
    "go_observation": ("src/go_observation/example.cpp", "go_observation"),
    "mcts": ("src/mcts/example.cpp", "mcts"),
    "search_move": ("src/search_move/example.cpp", "search_move"),
    "model": ("src/model/examples/forward.cpp", "model"),
    "search_inference": ("src/model/examples/branches.cpp", "search_inference"),
    "selfplay": ("src/selfplay/example.cpp", "selfplay"),
    "training_window": ("src/training_window/example.cpp", "training_window"),
    "replay_buffer": ("src/replay_buffer/example.cpp", "replay_buffer"),
    "training": ("src/training/example.cpp", "training"),
    "checkpoint": ("src/checkpoint/example.cpp", "training"),
    "plan": ("xiaqi/plan_example.py", None),
}
# 其余库直接用 CMake 目标名和自己的 main。checkpoint 示例链接 training，演示实际恢复。
FILE_ONLY = ("game_json", "engine_runtime")


def list_examples() -> None:
    """只读本机清单，便于把源文件复制出来修改。"""
    for name, (source, target) in EXAMPLES.items():
        kind = f"C++  {target}" if target else "Python"
        print(f"{name:20} {source:45} {kind}")
    print("自备 C++ (--file) 还可链接", *FILE_ONLY)
    print("自备 Python 使用 python --file 文件.py，--file - 从标准输入读代码")


@dataclass(frozen=True)
class Trial:
    """本次代码与输入文件相互独立。source 为 None 时从标准输入读取代码。"""

    target: str | None
    source: Path | None
    inputs: tuple[Path, ...]
    gpu: bool
    timeout: int
    tty: bool


def _file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"需要普通文件，不能用目录或符号链接：{path}")
    return path.resolve(strict=True)


def prepare(args: argparse.Namespace, *, tty: bool) -> Trial:
    """解析相对于调用目录的文件名，在准备镜像前拒绝无效输入或同名挂载。"""
    if args.example == "python" and args.file:
        target = None
        filename = args.file
    elif args.example in FILE_ONLY and args.file:
        target = args.example
        filename = args.file
    elif args.example in EXAMPLES:
        default, target = EXAMPLES[args.example]
        filename = args.file or ROOT / default
    else:
        raise ValueError("请选择 try --list 中的示例，或为自备程序指定 --file")
    source = None if filename == "-" else _file(Path(filename))
    suffix = ".cpp" if target else ".py"
    if source and source.suffix.lower() != suffix:
        raise ValueError(f"该示例需要 {suffix} 文件")
    inputs = tuple(_file(p) for p in args.input)
    if len({p.name for p in inputs}) != len(inputs):
        raise ValueError("--input 文件名重复，请逐个指定不同名称的文件")
    if args.timeout <= 0:
        raise ValueError("--timeout 需要正秒数")
    return Trial(target, source, inputs, args.gpu, args.timeout, tty)


def _mount(path: Path, dest: str) -> list[str]:
    # Docker --mount 采用 CSV。路径可以含空格、引号或逗号，缺失时不可自动创建宿主目录。
    spec = io.StringIO()
    csv.writer(spec).writerow(["type=bind", f"src={path}", f"dst={dest}", "readonly"])
    return ["--mount", spec.getvalue().rstrip()]


def _container(image: str, options: list[str], command: list[str], *,
               timeout: int | None = None, stdout: BinaryIO | None = None) -> int:
    name = "xiaqi-try-" + uuid.uuid4().hex
    argv = ["docker", "run", "--rm", "--init", "--name", name, "--network", "none",
            "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev", "-w", "/tmp",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-e", "HOME=/tmp",
            "-e", "OMP_NUM_THREADS=1", "--entrypoint", "", *options, image, *command]
    # 构建日志走 stderr，程序的 stdout 可以直接重定向给下一条命令。
    child = subprocess.Popen(argv, stdout=stdout)
    try:
        return child.wait(timeout=timeout)
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
        # 只结束本次前台容器。单独终止 Docker 客户端可能让容器继续运行。
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if child.poll() is None:
            child.terminate()
        child.wait()
        if isinstance(exc, KeyboardInterrupt):
            return 130
        print(f"试用运行超过 {timeout} 秒，已停止", file=sys.stderr)
        return 124


def _compile(image: str, target: str, source: Path, output: BinaryIO) -> int:
    # 镜像 ID 同时固定两次启动的工具链。卷中没有用户的输入文件。
    key = hashlib.sha256(f"{ROOT}\n{image}\nRelease".encode()).hexdigest()[:16]
    options = ["--volume", f"xiaqi-try-{key}:/cache", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    for item in ("CMakeLists.txt", "src", "tryout"):
        options += _mount(ROOT / item, "/project/" + item)
    options += _mount(source, "/code/main.cpp")
    command = ["flock", "/cache/lock", "bash", "/project/tryout/build.sh", target]
    return _container(image, options, command, stdout=output)


def run(trial: Trial, image: str) -> int:
    """准备一个新的临时目录，成功编译后才运行。返回编译或运行退出码，超时 124，中断 130。"""
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                                       text=True).strip()
    with tempfile.TemporaryDirectory(prefix="xiaqi-try-") as folder:
        temp = Path(folder)
        # 私有临时目录只挂载这一个文件。编译进程没有越过 Linux 文件权限的能力。
        source = temp / ("main.cpp" if trial.target else "main.py")
        print(f"源码 {trial.source or '标准输入'} → /code/{source.name}", file=sys.stderr)
        source.write_bytes(trial.source.read_bytes() if trial.source else sys.stdin.buffer.read())
        source.chmod(0o644)
        options = ["-e", "XIAQI_RUNS_DIR=/tmp/runs"]
        if sys.platform.startswith("linux") and os.getuid():
            options += ["--user", f"{os.getuid()}:{os.getgid()}"]
        if trial.source is not None:
            options.append("-it" if trial.tty else "-i")
        if trial.gpu:
            options += ["--gpus", "all"]
        else:
            options += ["-e", "NVIDIA_VISIBLE_DEVICES=void"]
        if trial.target:
            program = temp / "program"
            with program.open("xb") as output:
                rc = _compile(image_id, trial.target, source, output)
            if rc:
                return rc
            program.chmod(0o755)
            options += _mount(program, "/code/program")
            command = ["/code/program"]
        else:
            options += _mount(ROOT / "xiaqi", "/project/xiaqi")
            options += _mount(source, "/code/main.py")
            options += ["-e", "PYTHONPATH=/project"]
            command = ["python", "-B", "-u", "/code/main.py"]
        for path in trial.inputs:
            dest = "/input/" + path.name
            print(f"只读输入 {dest}", file=sys.stderr)
            options += _mount(path, dest)
        return _container(image_id, options, command, timeout=trial.timeout)
