# xiaqi

这是一个个人围棋实验。**9、11、13、15、17、19 路**都支持自对弈、存谱、复盘、训练和续训。在同一实验里，可以[按尺寸配置自对弈](xiaqi/README.md#按尺寸配置自对弈)、管理[多个经验池](xiaqi/README.md#多个经验池共存)，用一份[循环计划](xiaqi/README.md#编写循环计划)安排各尺寸的采棋、分开训练或联合更新。中断后用 `resume` 接着执行。[棋盘与动作](src/go_env/README.md#棋盘尺寸与动作) · [混合尺寸读谱](src/engine/README.md#独立复盘) · [选择棋盘尺寸](xiaqi/README.md#选择棋盘尺寸)

每走一手，引擎从真实局面搜索，把选中的着法和根访问次数写进棋谱。Python 逐盘提交 PostgreSQL，C++ 引擎复盘、采样并更新模型。下一轮自对弈直接使用更新后的权重。可以只采棋、只训练，也可以交替运行。

**当前使用[潜空间模型](docs/模型架构.md)。** 表征网络编码段起点，动力学沿选定动作推演，预测网络为每个局面更新整张棋盘。落点分数来自交叉点，pass 和当前执子方的胜负价值来自同一个 CLS。[正式配置](xiaqi/configs/first_train.toml)统一宽度 512，三部分各 12、6、2 层，每手 4 个潜向量。MCTS 按真实棋规推进，每五手在非终局边界重新编码。默认缓存本段祖先的动力学 K/V 和最终 Z。[模型调用](src/model/README.md) · [搜索与训练](docs/搜索与训练.md) · [模型验收](docs/验收/潜空间模型/README.md) · [加速设置与实测](docs/验收/自博弈加速/README.md)

当前潜空间模型使用 `XIAQI-7`。已有实验在配置与身份匹配时可从完整检查点 `resume`。更换模型结构请另建实验，其他格式的文件用对应版本读取。[文件格式与发布](src/checkpoint/README.md#文件格式与发布) · [跨版本续训核对](docs/验收/工程维护/README.md#从同一个旧快照继续)

## 构建和测试

宿主机使用 Python 3.11+ 和 Docker。训练、完整测试和环境检查使用 Docker Compose 和可用的 NVIDIA GPU。[单独试用](#单独试用一个模块)默认走 CPU。Windows 在 PowerShell 运行，Linux 可将命令中的 `python` 换成 `python3`。下列命令以仓库根目录为工作目录。也可直接指定 [launch.py](launch.py) 的绝对路径，`--config` 相对**调用时**的目录解析。启动器只依赖标准库。[容器配置](compose.yaml) · [镜像版本](docker/Dockerfile)

```sh
python launch.py prepare
python launch.py doctor
python launch.py test
```

`prepare` 构建开发镜像和全部 Release 目标。`doctor` 检查现有镜像、依赖、GPU 和二进制。`test` 增量构建并执行 CTest。实验启动时缺镜像才自动构建，已有镜像复用，Ninja 只增量编译引擎及复盘程序。Dockerfile 有变化时重新 `prepare`，或用全局选项 `--build`。如果 Docker Hub 连接超时，可先在 PowerShell 设置 `$env:PYTORCH_REGISTRY = 'ghcr.io'`，再执行 `prepare`。容器内可按[模块标签](docs/模块索引.md)运行 `ctest --test-dir build -L '^engine$' --output-on-failure`。

开发镜像将 PyTorch 忽略 CMake 默认显卡架构、未找到独立 Kineto 库这两条提示放在详细输出中。实际选用的 CUDA 编译参数仍然可见。[查看原文与复核镜像](tests/libtorch/README.md#cmake-构建提示)

[宿主启动器](launch.py) 透传前台终端和 Compose 退出码，重定向时使用非 TTY。Linux 普通用户挂载项目时，[容器内用户入口](docker/host_user.py) 尽可能沿用宿主 UID/GID 创建文件，用户记录只在临时容器中生效。避免在同一实验上交替用不同系统用户写入。外部配置文件单独只读挂载，含空格的路径请加引号。可用 `python launch.py --help` 和 `python launch.py resume --help` 查看参数。

## 单独试用一个模块

在仓库根目录执行。查看清单不需要 Docker，运行示例复用开发镜像，默认使用 CPU 和临时空间。无需创建训练实验。

```text
python launch.py try --list
python launch.py try go_env
python launch.py try mcts
python launch.py try plan
```

[试用手册](tryout/README.md)介绍怎样用 `--file` 或标准输入写自己的 C++ 和 Python、用 `--input` 提供单个只读文件。[模块索引](docs/模块索引.md)可按问题查找示例和正式测试。

## 跑通自对弈与训练

先用 [CPU 小模型](xiaqi/configs/small.toml) 跑通混合、跨进程续训和完整核验。换尺寸时复制这份配置，同时改 `[selfplay]` 和 `[[plan]]` 中的 `board_size`，用新实验名和副本路径执行 `new`。[六种尺寸的短局验收](xiaqi/README.md#选择棋盘尺寸)。Compose 即使跑 CPU 用例也需要 GPU 运行环境。

```sh
python launch.py new loop-demo --config xiaqi/configs/small.toml --mode mixed --steps 3 --show-games 1
python launch.py resume loop-demo --mode mixed --steps 1
python launch.py doctor loop-demo --verify
```

要看多尺寸计划，可用 [9 路与 19 路的短局配置](xiaqi/configs/plan_demo.toml)。[分三次运行](xiaqi/README.md#复现联合训练与续训)可核对实际盘数、逐池抽样量和跨循环续训。

首次正式实验可先单独初始化第 0 步。将 `model-a` 换成自己的新实验名。下面各条 `resume` 是可独立选择的日常命令，均读取**指定实验**的最新完整恢复点。[首训模板](xiaqi/configs/first_train.toml)

```sh
python launch.py new model-a --config xiaqi/configs/first_train.toml --init-only
python launch.py resume model-a --mode mixed --duration 8.5h --show-games 8
python launch.py resume model-a --mode mixed --steps 12
python launch.py resume model-a --mode collect --games 160
python launch.py resume model-a --mode train --steps 6
```

`--steps` 是本次新增的完整更新数。只设时长时忽略模板默认步数，两项都设时先到者生效。纯训练要求棋谱池已达标。启动器复用容器内的 `python -m xiaqi` 和实验专用 PostgreSQL 生命周期，无需手动开库。

手动停止只用前台 **Ctrl+C**，等待摘要和进程退出，再执行 `resume`。到时和 Ctrl+C 都等当前自对弈调度轮或完整训练步结束，提交已交付的完局，舍弃并行中的未完局，补存最新进度。下一次混合运行从未完成的批次或下一完整训练步继续。详见[调度、归档和故障恢复](xiaqi/README.md)。

## 查看已完成的棋局和训练曲线

在另外的终端分别启动。默认只向宿主回环地址发布端口，可用 `--port` 改端口。关闭查看服务不影响训练。

```sh
python launch.py viewer model-a
python launch.py tensorboard model-a
```

[本机复盘](http://127.0.0.1:8000) · [复盘与认输试算](xiaqi/viewer/README.md) · [自动认输](xiaqi/README.md#自动认输) · [本机 TensorBoard](http://127.0.0.1:6006) · [指标与续训曲线](xiaqi/metrics/README.md)

## 从哪里继续读

| 想了解什么 | 入口 |
| --- | --- |
| 从 ROOT 和动作前缀怎样得到策略，实走后怎样换根 | [模型架构](docs/模型架构.md) · [搜索与训练](docs/搜索与训练.md) |
| 怎样调整跨盘合批、检查等待与实际批量 | [合批配置](xiaqi/README.md#自对弈推理合批) · [调度规则](src/selfplay/README.md#跨盘合批) · [回执统计](src/engine/协议.md#合批统计) |
| 如何核对潜空间推理、训练和缓存 | [模型与分支推理](src/model/README.md) · [独立梯度核对](src/training/README.md) · [验收与复测](docs/验收/README.md) |
| 未来如何扩展到多机采集 | [多机采集](docs/发展规划/未来/多机采集.md) · [阶段与验收](docs/发展规划/未来/多机采集验收.md) |
| 一个功能的公开接口、实现和代表性测试在哪里 | [模块索引](docs/模块索引.md) |
| 怎样验证训练闭环、测量缓存命中率和吞吐 | [实验记录与复现命令](docs/实验记录.md) |
| 有哪些备选设计，当时为什么保留 Decoder ROOT | [点子](docs/点子/README.md) · [困惑](docs/困惑/README.md) · [人机与观战设想](docs/点子/README.md#可选扩展) |
| 怎样修改和交付模块 | [项目开发规则](AGENTS.md) · [开发约定](docs/开发约定.md) |

[MiniZero 参考源码](third_party/README.md)提供棋规、搜索和自对弈的实现参考。

## 模型与实验备份

### Encoder–Decoder（`model-a` 第 804 步）

这一版 Encoder–Decoder 代码与验证报告保留在 [`release/v5`](https://github.com/Xingqian-She/xiaqi/tree/release/v5) 分支。

[百度网盘下载项目备份](https://pan.baidu.com/s/17T3fe7c97s4iLZoQnkOFXw?pwd=upnn) · 提取码 `upnn` · 代码版本 `dc619c2`

备份包含第 804 步的完整训练状态和棋谱库。要[继续训练](xiaqi/README.md#实验目录与续训)，请将备份解压到独立目录，按包内的 README 构建环境，再运行 `python launch.py doctor model-a --verify` 核对恢复点。

包内还保留了[第 800 步 Decoder/MCTS 验证实验](https://github.com/Xingqian-She/xiaqi/blob/94dbcfd8bb51c054f90a135c86000b7be0dd8d57/validation/decoder-mcts/reports/a800/README.md)的输入和结果，包括从第 0 步到第 800 步每 100 步保存一次的 9 份权重。

### AlphaZero（`release/v2`）

[百度网盘下载 9 路自对弈训练备份](https://pan.baidu.com/s/1C5g6j9DBtn2yTkeNxgfwNQ?pwd=mj3m) · 提取码 `mj3m`

如需继续训练，请按压缩包内的 `备份恢复.md` 操作。
