"""私有子进程。持有继承的实验写锁，stdin 到达 EOF 时完成关库后退出。"""

import os
import pwd
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def _pg(command: list[str], owner: pwd.struct_passwd) -> None:
    identity = dict(user=owner.pw_uid, group=owner.pw_gid, extra_groups=[]) if os.geteuid() == 0 else {}
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, **identity)
    if result.returncode:
        raise RuntimeError(f"{command[0]}：{result.stderr.strip()} {result.stdout.strip()}")


def _serve(data: Path, create: bool) -> None:
    owner = pwd.getpwnam("postgres") if os.geteuid() == 0 else pwd.getpwuid(os.geteuid())
    if not (data / "PG_VERSION").is_file():
        if not create or (data.exists() and (not data.is_dir() or any(data.iterdir()))):
            raise FileNotFoundError(f"缺少原 PostgreSQL 数据库或目录不完整：{data}")
        with tempfile.TemporaryDirectory(prefix=".initdb-", dir=data.parent) as temp:
            if os.geteuid() == 0:
                os.chown(temp, owner.pw_uid, owner.pw_gid)
            _pg(["initdb", "-D", temp, "-U", "xiaqi", "--locale=C", "--encoding=UTF8",
                 "--auth-local=trust", "--auth-host=reject"], owner)
            Path(temp).replace(data)
    with tempfile.TemporaryDirectory(prefix="xiaqi-pg-") as runtime:
        if os.geteuid() == 0:
            os.chown(runtime, owner.pw_uid, owner.pw_gid)
        log = Path(runtime) / "postgres.log"
        control = ["pg_ctl", "-D", str(data), "-w"]
        try:
            _pg([*control, "start", "-l", str(log), "-o", f"-h '' -k {shlex.quote(runtime)}"], owner)
        except RuntimeError as exc:
            detail = log.read_text(errors="replace") if log.exists() else ""
            raise RuntimeError(f"启动 PostgreSQL {data} 失败：{exc}\n{detail}") from exc
        try:
            print(runtime, flush=True)
            sys.stdin.buffer.read()
        finally:
            _pg([*control, "stop", "-m", "fast"], owner)


if __name__ == "__main__":
    try:
        _serve(Path(sys.argv[1]), sys.argv[2] == "new")
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
