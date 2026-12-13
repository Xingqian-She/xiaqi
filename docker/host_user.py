"""Linux 的普通用户挂载项目时以宿主身份创建文件。只修改临时容器自己的用户记录。"""

import os
import pwd
import sys
from pathlib import Path


def main() -> None:
    """为 initdb 提供有效的用户名，放弃 root，再原位执行宿主启动器传入的 argv。"""
    uid, gid = map(int, sys.argv[1:3])
    # rootless Docker 已将项目宿主拥有者映射为容器 root。
    if os.geteuid() == 0 and Path("/workspace").stat().st_uid != 0:
        try:
            pwd.getpwuid(uid)
        except KeyError:
            with open("/etc/passwd", "a", encoding="utf8") as db:
                db.write(f"xiaqi{uid}:x:{uid}:{gid}::/tmp:/bin/sh\n")
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
        os.environ["HOME"] = "/tmp"
    os.execvp(sys.argv[3], sys.argv[3:])


if __name__ == "__main__":
    main()
