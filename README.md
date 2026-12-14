# xiaqi

这是一个个人 9×9 围棋实验。每走一手，引擎从真实局面搜索，把选中的着法和根访问次数写进棋谱。Python 逐盘提交 PostgreSQL，C++ 引擎复盘、采样并更新模型。下一轮自对弈直接使用更新后的权重。可以只采棋、只训练，也可以交替运行。

模型借鉴 MuZero 用假想动作搜索的思路。每个新叶沿真实历史按棋规推进。32 层 Encoder 在真实根和分段起点生成局面记忆，4 层 Decoder 读取段内动作。Decoder 根据动作前缀读取根记忆，给出策略分数、独立胜负价值和终局净分差的均值与标准差。训练还学习完整分差分布，搜索使用统计量兼顾胜负与目数。模型前向已用同一份权重核对 9、13、19 路，棋规、自对弈和训练闭环使用 9 路。[模型架构](docs/模型架构.md) · [搜索与训练](docs/搜索与训练.md)

## 构建和测试

宿主机使用 Python 3.11+、Docker Compose 和可用的 NVIDIA GPU。Windows 在 PowerShell 运行，Linux 可将命令中的 `python` 换成 `python3`。下列命令以仓库根目录为工作目录。也可直接指定 [launch.py](launch.py) 的绝对路径，`--config` 相对**调用时**的目录解析。启动器只依赖标准库。[容器配置](compose.yaml) · [镜像版本](docker/Dockerfile)

```sh
python launch.py prepare
python launch.py doctor
python launch.py test
```

`prepare` 构建开发镜像和全部 Release 目标。`doctor` 检查现有镜像、依赖、GPU 和二进制。`test` 增量构建并执行 CTest。实验启动时缺镜像才自动构建，已有镜像复用，Ninja 只增量编译引擎及复盘程序。Dockerfile 有变化时重新 `prepare`，或用全局选项 `--build`。如 Docker Hub 连接超时可用 `docker compose build --build-arg PYTORCH_REGISTRY=ghcr.io dev`。容器内可按[模块标签](docs/模块索引.md)运行 `ctest --test-dir build -L '^engine$' --output-on-failure`。

[宿主启动器](launch.py) 透传前台终端和 Compose 退出码，重定向时使用非 TTY。Linux 普通用户挂载项目时，[容器内用户入口](docker/host_user.py) 尽可能沿用宿主 UID/GID 创建文件，用户记录只在临时容器中生效。避免在同一实验上交替用不同系统用户写入。外部配置文件单独只读挂载，含空格的路径请加引号。可用 `python launch.py --help` 和 `python launch.py resume --help` 查看参数。

## 跑通自对弈与训练

先用 [CPU 小模型](xiaqi/configs/small.toml) 跑通混合、跨进程续训和完整核验。Compose 即使跑 CPU 用例也需要 GPU 运行环境。

```sh
python launch.py new loop-demo --config xiaqi/configs/small.toml --mode mixed --steps 3 --show-games 1
python launch.py resume loop-demo --mode mixed --steps 1
python launch.py doctor loop-demo --verify
```

首次正式实验可先单独初始化第 0 步。将 `go9` 换成自己的新实验名。下面各条 `resume` 是可独立选择的日常命令，均读取**指定实验**的最新完整恢复点。[首训模板](xiaqi/configs/first_train.toml)

```sh
python launch.py new go9 --config xiaqi/configs/first_train.toml --init-only
python launch.py resume go9 --mode mixed --duration 8.5h --show-games 8
python launch.py resume go9 --mode mixed --steps 12
python launch.py resume go9 --mode collect --games 160
python launch.py resume go9 --mode train --steps 6
```

`--steps` 是本次新增的完整更新数。只设时长时忽略模板默认步数，两项都设时先到者生效。纯训练要求棋谱池已达标。启动器复用容器内的 `python -m xiaqi` 和实验专用 PostgreSQL 生命周期，无需手动开库。

手动停止只用前台 **Ctrl+C**，等待摘要和进程退出，再执行 `resume`。到时和 Ctrl+C 都等当前推理批或完整更新结束，提交已交付的完局，舍弃并行中的未完局，补存最新进度。下一次混合运行接着补齐本轮。详见[调度、归档和故障恢复](xiaqi/README.md)。旧实验和旧格式保留供分析，请用新名字开始。

## 在 Docker 主机上续训 go9

在实验停止时用 `python launch.py pack go9` 生成可上传的独立目录。按[云端启动与返回本机](xiaqi/cloud/README.md)填写北京时间截止时间，脚本从原实验续训并提前一小时收尾。已有 go9 使用[自动认输](xiaqi/README.md#自动认输)和[每日备份](xiaqi/backup/README.md)。新建实验的首训模板仍按原规则运行。

## 查看已完成的棋局和训练曲线

在另外的终端分别启动。默认只向宿主回环地址发布端口，可用 `--port` 改端口。关闭查看服务不影响训练。

```sh
python launch.py viewer go9
python launch.py tensorboard go9
```

[本机复盘](http://127.0.0.1:8000) · [复盘与认输试算](xiaqi/viewer/README.md) · [本机 TensorBoard](http://127.0.0.1:6006) · [指标与续训曲线](xiaqi/metrics/README.md)

## 从哪里继续读

| 想了解什么 | 入口 |
| --- | --- |
| 从 ROOT 和动作前缀怎样得到策略，实走后怎样换根 | [模型架构](docs/模型架构.md) · [搜索与训练](docs/搜索与训练.md) |
| 一个功能的公开接口、实现和代表性测试在哪里 | [模块索引](docs/模块索引.md) |
| 正式配置怎样选定，缓存的吞吐和显存怎样测 | [实验记录与复现命令](docs/实验记录.md) |
| 有哪些备选设计，当时为什么保留 Decoder ROOT | [点子](docs/点子/README.md) · [困惑](docs/困惑/README.md) · [人机与观战设想](docs/点子/README.md#可选扩展) |
| 怎样修改和交付模块 | [项目开发规则](AGENTS.md) · [开发约定](docs/开发约定.md) |

此前的 AlphaZero 版本保存在 `release/v2`，当时的 9 路训练配置可从 Git 历史读取。MiniZero 子模块提供棋规、搜索和自对弈方面的实现参考。[历史版本与原始记录](docs/实验记录.md#历史版本) · [MiniZero 参考源码](third_party/README.md)
