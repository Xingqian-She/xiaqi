#!/bin/bash
# 由宿主在试用卷锁内调用。Ninja 复用项目库，本次程序的对象和可执行文件都在 /tmp。
set -euo pipefail
cd /cache
target="xiaqi_try_$1"
# 首次可能只配置了不依赖 Torch 的库。按需扩展一次，之后切换示例不重新配置。
if [[ ! -f build.ninja ]] || ! ninja -t query "$target" >/dev/null 2>&1; then
    cmake -S /project -B . -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_SKIP_INSTALL_RULES=ON \
        -DXIAQI_TRY_TARGET:STRING="$1" -DXIAQI_TRY_DIR=/tmp/probe >&2
fi
# 先读完整个命令组再启动耗时的编译。只有程序写入标准输出，无需可写的宿主挂载。
{
    cmake --build . --target "$target" --parallel 2 >&2
    cat "/tmp/probe/$target"
}
