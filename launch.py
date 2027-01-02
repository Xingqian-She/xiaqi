"""Windows / Linux 宿主入口，只负责 Compose、构建、路径和前台终端。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from tryout import runner
from xiaqi.cli import parser

ROOT = Path(__file__).resolve().parent
COMPOSE = ["docker", "compose"]
CONFIGURE = "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON"
BUILD = "cmake --build build --parallel 2"
CHECK = """import shutil, torch, fastapi, uvicorn, psycopg, tensorboard, httpx
from pathlib import Path
for name in ("pg_ctl","initdb","cmake","ninja","tensorboard"):
    if not shutil.which(name):
        raise SystemExit(f"缺少 {name}")
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("无法使用 CUDA，请检查宿主驱动和 Docker GPU 支持")
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory//2**20, "MiB")
for exe in ("xiaqi_engine","xiaqi_replay"):
    if not Path("build/src/engine",exe).is_file():
        raise SystemExit("缺少构建产物，请运行 prepare")
print("运行依赖和构建产物已找到")
"""


def container_command(args: argparse.Namespace, argv: list[str], *, tty: bool) -> list[str]:
    """生成不经宿主 shell 的参数列表。用户实参只作为独立 argv 传入容器。"""
    cmd = [*COMPOSE, "run", "--rm", "--no-deps", "--pull", "never"]
    if not tty:
        cmd.append("-T")
    cmd.extend(["-e", "OMP_NUM_THREADS=1", "-e", "PYTHONDONTWRITEBYTECODE=1"])
    op = args.command
    if op in {"viewer", "tensorboard"}:
        from xiaqi.experiment.files import experiment_root

        root = experiment_root(args.name, ROOT / "runs")
        if not root.is_dir() or not 0 < args.port <= 65535:
            raise ValueError("请检查实验目录或端口范围 1–65535")
        port = str(args.port)
        cmd.extend(["-p", f"127.0.0.1:{port}:{port}"])
        task = (
            ["python", "-m", "xiaqi.viewer", args.name]
            if op == "viewer"
            else ["tensorboard", "--logdir", f"/workspace/runs/{args.name}/tensorboard", "--load_fast=false"]
        )
        task.extend(["--host", "0.0.0.0", "--port", port])
    elif op in {"prepare", "test"}:
        script = f"{CONFIGURE} && {BUILD}"
        if op == "test":
            script += " && ctest --test-dir build --parallel 2 --output-on-failure"
        task = ["bash", "-ec", script]
    elif op == "doctor" and not args.name:
        if args.verify:
            raise ValueError("--verify 需指定实验名")
        task = ["python", "-c", CHECK]
    else:
        forwarded = list(argv)
        if args.build:
            forwarded.pop(0)
        if op == "new" and args.config is not None:
            source = args.config.resolve(strict=True)
            if not source.is_file():
                raise ValueError("--config 须为文件")
            if source.is_relative_to(ROOT):
                dest = "/workspace/" + source.relative_to(ROOT).as_posix()
            else:
                dest = "/tmp/xiaqi-config.toml"
                cmd.extend(["-v", f"{source}:{dest}:ro"])
            i = next(i for i, v in enumerate(forwarded) if v == "--config" or v.startswith("--config="))
            size = 2 if forwarded[i] == "--config" else 1
            forwarded[i : i + size] = ["--config", dest]
        task = ["python", "-m", "xiaqi", *forwarded]
        if op not in {"doctor", "inspect"} or getattr(args, "verify", False):
            # 编译命令固定。exec 保持前台终端，定时和 Ctrl+C 由调度器处理。
            script = (
                f"if [ ! -f build/build.ninja ]; then {CONFIGURE}; fi\n"
                f"{BUILD} --target xiaqi_engine xiaqi_replay\n" + 'exec "$@"'
            )
            task = ["bash", "-ec", script, "launch", *task]
    cmd.append("dev")
    if sys.platform.startswith("linux") and os.getuid():
        cmd.extend(["python", "docker/host_user.py", str(os.getuid()), str(os.getgid())])
    return cmd + task


def foreground(command: list[str], *, preparing_trial: bool = False) -> int:
    """继承终端，父进程收到 Ctrl+C 后继续等前台 Compose 自行收尾，透传退出码。"""
    # 首次准备镜像时，标准输入可能是试用源码，标准输出留给程序。
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL if preparing_trial else None,
                             stdout=sys.stderr if preparing_trial else None)
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def main(argv: list[str]) -> int:
    """按需准备缺失镜像，已有镜像仅在 prepare 或 --build 时显式重建。"""
    args = parser(host=True).parse_args(argv)
    try:
        tty = sys.stdin.isatty() and sys.stdout.isatty()
        trial = None
        if args.command == "try":
            if args.list:
                if args.example or args.file or args.input or args.gpu:
                    raise ValueError("--list 仅列出示例，请单独使用")
                runner.list_examples()
                return 0
            trial = runner.prepare(args, tty=tty)
        else:
            command = container_command(args, argv, tty=tty)
        image = subprocess.check_output([*COMPOSE, "config", "--images"], cwd=ROOT, text=True).strip()
        build = args.command == "prepare" or args.build
        if not build:
            missing = subprocess.run(
                ["docker", "image", "inspect", image],
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if missing:
                subprocess.run(["docker", "info"], cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
                if args.command == "doctor":
                    raise RuntimeError("本地没有开发镜像，请先运行 prepare")
                build = True
        if build:
            code = foreground([*COMPOSE, "build", "dev"], preparing_trial=trial is not None)
            if code:
                return code
        if trial is not None:
            return runner.run(trial, image)
        return foreground(command)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"启动失败，请检查 Docker Compose 和路径。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if os.name == "nt":
        # 重定向到日志时也与 Compose 的 UTF-8 输出一致。
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
