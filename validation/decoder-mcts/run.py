"""从本目录启动。宿主只用标准库，推理容器只允许写入本验证目录。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from src.files import HERE, ROOT


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", metavar="NAME", help="源实验停机后，生成一份独立输入")
    group.add_argument("--test", action="store_true", help="隔离 CPU 小模型验收")
    group.add_argument("--compare", nargs=2, metavar=("FIRST", "SECOND"), help="只读复核两次结果")
    group.add_argument("--resume", metavar="RESULT", help="按原赛程接续未完成结果")
    parser.add_argument("--step", type=int, help="冻结指定周期归档，默认最高有效步")
    parser.add_argument("--input", help="冻结清单名")
    parser.add_argument("--suite", choices=("default", "full"), help="默认主赛与教学诊断，full 加全部扩展赛")
    parser.add_argument(
        "--batch", type=int, choices=range(1, 33), metavar="1..32", help="同色同时评估的局数，默认 16"
    )
    parser.add_argument("--branches", action="store_true", help="追加固定局面的分支续弈")
    args = parser.parse_args()
    if args.step is not None and not args.freeze:
        parser.error("--step 仅用于 --freeze")
    if any((args.freeze, args.resume, args.compare, args.test)) and any(
        (args.input, args.suite, args.batch, args.branches)
    ):
        parser.error("清单、赛程、分支与批量仅用于新一轮运行")
    return args


def container() -> int:
    """复用开发镜像。只读挂载仓库，训练库在验证运行时被遮蔽。"""
    work = "/workspace/validation/decoder-mcts"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--gpus",
        "all",
        "--network",
        "none",
        "-v",
        f"{ROOT}:/workspace:ro",
        "-v",
        f"{HERE}:{work}:rw",
        "-w",
        work,
        "-e",
        "PYTHONPATH=/workspace",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "DECODER_CONTAINER=1",
    ]
    if "--freeze" not in sys.argv and not any(x.startswith("--freeze=") for x in sys.argv):
        cmd += ["--tmpfs", "/workspace/runs:ro"]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "validation/decoder-mcts",
                "src",
                "xiaqi",
                "docker",
                "CMakeLists.txt",
            ],
            cwd=ROOT,
            encoding="utf8",
        )
        cmd += ["-e", f"VALIDATION_GIT={head} {dirty.strip()}"]
    except (OSError, subprocess.CalledProcessError):
        pass  # 无 Git 的副本仍按实际源文件取摘要并归档。
    cmd += ["xiaqi/dev:local"]
    if hasattr(os, "getuid") and os.getuid() != 0:
        cmd += ["python", "/workspace/docker/host_user.py", str(os.getuid()), str(os.getgid())]
    return subprocess.call([*cmd, "python", "-u", "run.py", *sys.argv[1:]])


def main() -> int:
    args = arguments()
    if args.compare:
        from src.compare import compare

        print(compare(*(HERE / path for path in args.compare)))
        return 0
    if not os.getenv("DECODER_CONTAINER"):
        return container()
    os.chdir(HERE)
    if not Path("build/build.ninja").exists():
        subprocess.run(
            ["cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"], check=True
        )
    targets = ["decoder_probe"]
    if args.test:
        targets += ["validation_test", "xiaqi_engine"]
    subprocess.run(["cmake", "--build", "build", "-j", "4", "--target", *targets], check=True)
    if args.test:
        subprocess.run(["ctest", "--test-dir", "build", "--output-on-failure"], check=True)
        subprocess.run([sys.executable, "-m", "unittest", "-v", "src.validation_test"], check=True)
    elif args.freeze:
        from src.freeze import freeze

        freeze(args.freeze, args.step)
    else:
        from src.run_suite import run

        run(args)
    return 0


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
