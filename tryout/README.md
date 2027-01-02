# 试用公开接口

在仓库根目录运行。`--list` 只读本地清单，列出可复制的源文件和 CMake 链接目标。其余命令需要 Docker，使用与[主项目](../README.md#构建和测试)相同的开发镜像。缺镜像时首次运行会构建它。

```text
python launch.py try --list
python launch.py try go_env
python launch.py try mcts
python launch.py try plan
```

想观察换号时，复制 [MCTS 示例](../src/mcts/example.cpp) 到自己的 `tmp/example.cpp`。把深度 2 的叶值从 `0.8f` 改成 `-0.8f`，执行 `python launch.py try mcts --file tmp/example.cpp`。第三次回传仍经过两层，边 1 的两次回报为 0 和 −0.8，均值随之变为 −0.4。保留原示例可随时重跑对照。

## 自己写几行

`mcts` 选择与内置示例相同的库和头文件。自备一个带 `main` 的 C++20 源文件，像模块内的调用者一样使用公开头文件。下例可直接在 PowerShell 里粘贴。

```powershell
@'
#include "go_env/go_env.h"
#include <iostream>
int main() {
    xiaqi::GoEnv env({xiaqi::BoardSize{13}});
    std::cout << env.board_size().pass() << ' ' << env.legal_actions().size() << '\n';
}
'@ | python launch.py try go_env --file -
```

输出 `169 170`。所有 C++ 示例都可换成自己的源文件。还可直接为 `game_json` 和 `engine_runtime` 提供 `--file`。目标决定依赖，编译器自行处理项目头文件、链接库和 LibTorch。工具只接收本次源文件，旁边的自备头文件或脚本不会一起挂载。

Python 可以导入 `xiaqi`。试用程序的工作目录是临时目录。需读取数据时用 `--input` 指定一个已有普通文件，按文件名挂到 `/input/` 下。可重复指定，文件名须互异。目录、符号链接、缺失文件和同名输入会在启动前被拒绝。

```powershell
'import json; print(len(json.load(open("/input/9.json"))))' | python launch.py try python --file - --input docs/验收/自博弈加速/数据/9.json
```

Linux 也可用 `python launch.py try python --file - <<'PY'` 传入源代码，最后用独占一行的 `PY` 结束。`--file -` 会把标准输入全部用作源代码，运行时读到文件结束。需要 `input()`、`std::cin` 或管道数据时使用普通文件，例如 `python launch.py try python --file tmp/example.py`。只读挂载阻止程序改写文件，宿主仍可能修改原件，复核实验宜选冻结的输入。

## 运行和排错

- 默认使用 CPU 和单线程 OpenMP。需要 CUDA 时给出 `--gpu`，代码也要选择对应设备。运行限时默认为 120 秒，`--timeout 10` 将其改为 10 秒，不计镜像准备和编译。
- 程序输出走标准输出。源码到容器路径的映射、输入名、编译诊断和 Python 异常走标准错误。编译或链接失败即返回非零，不运行旧程序。程序返回码直接传回，超时返回 124，Ctrl+C 中止当前容器通常返回 130。
- 运行容器只读使用本次程序，Python 另可读取项目包。没有外部网络、项目工作区、正式数据库、模型、恢复点、Git 目录或 Docker 套接字。`HOME`、当前目录和 `XIAQI_RUNS_DIR` 都位于一次性 `/tmp` 中。不会自动启动引擎或 PostgreSQL。这里适合自用且能审阅的代码。程序仍消耗宿主的计算资源，不能用它安全地运行来历不明的代码。
- [构建脚本](build.sh)在单独容器里从[项目目标](../CMakeLists.txt)增量编译。首次使用一个库需要编译其依赖。首次只试棋规或搜索树时跳过 Torch 检测。首次选用依赖 Torch 的库时再扩展 CMake 构建目标，来回切换后仍可复用已编译的库。试用缓存按工作副本和实际镜像隔离，同一缓存的构建串行，运行互不阻塞。每次重新生成自己的对象和程序，结束后回收临时文件。只读输入仅在运行时挂载。
- WSL 里从 Windows 挂载盘连续运行时，若 `pwd -P` 或 `os.getcwd()` 也报目录不存在，先重新进入仓库。也可以从 Linux 主目录调用 `python3 /mnt/d/py/xiaqi/launch.py try mcts`，按自己的位置替换路径。自备文件和输入可给绝对路径。
- 构建卷名以 `xiaqi-try-` 开头。可用 `docker volume ls --filter name=xiaqi-try-` 查看。需要释放空间时，先核对具体卷名和使用情况，确认没有活动构建后只处理目标卷。下一次会重新编译。

## 复核试用环境

第一条命令只用宿主标准库。第二条用 Docker 检查输入、隔离、失败和重试。第三条遍历清单，逐个运行原始示例，检查退出码和输出。首次编译 Torch 相关库可能需要几分钟。后两条也可合用 `python -m unittest tryout.smoke`。

```text
python -m unittest launch_test tryout.runner_test
python -m unittest tryout.smoke.DockerSmoke
python -m unittest tryout.smoke.ExampleSmoke
```

[宿主实现](runner.py) · [参数和隔离测试](runner_test.py) · [实际 Docker 测试](smoke.py) · [按功能选示例](../docs/模块索引.md)
