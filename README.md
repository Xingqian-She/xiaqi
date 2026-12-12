# xiaqi

这是一个个人 9×9 围棋实验。每走一手，引擎从真实局面搜索，把选中的着法和根访问次数写进棋谱。Python 逐盘提交 PostgreSQL，C++ 引擎复盘、采样并更新模型。下一轮自对弈直接使用更新后的权重。可以只采棋、只训练，也可以交替运行。

模型借鉴 MuZero 用假想动作搜索的思路。每个新叶沿真实历史按棋规推进。32 层 Encoder 在真实根和分段起点生成局面记忆，4 层 Decoder 读取段内动作。Decoder 根据动作前缀读取根记忆，给出下一手的策略分数、胜负价值和辅助分差。模型前向已用同一份权重核对 9、13、19 路，棋规、自对弈和训练闭环使用 9 路。[模型架构](docs/模型架构.md) · [搜索与训练](docs/搜索与训练.md)

## 构建和测试

在**宿主机的仓库根目录**运行。Compose 的 `dev` 服务使用 Linux 容器并请求 NVIDIA GPU，即使下面的小模型选择 CPU，也沿用这个容器配置。镜像包含 PyTorch/LibTorch、CUDA、CMake、Ninja 和 PostgreSQL。[容器配置](compose.yaml) · [镜像版本](docker/Dockerfile)

```sh
docker compose build dev
docker compose run --rm -T dev cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
docker compose run --rm -T dev cmake --build build --parallel 2
docker compose run --rm -T dev ctest --test-dir build --output-on-failure
```

如果 Docker Hub 连接超时，构建命令可换为 `docker compose build --build-arg PYTORCH_REGISTRY=ghcr.io dev`。按功能运行部分测试时，在 CTest 命令中加 `-L 标签`。[模块与测试标签](docs/模块索引.md)

## 跑通自对弈与训练

构建完成后，仍在**宿主机的仓库根目录**执行下面一行。选一个新的实验名，示例使用 `loop-demo`。

```sh
docker compose run --rm -T -e OMP_NUM_THREADS=1 dev python -m xiaqi new loop-demo --config xiaqi/configs/small.toml --mode mixed --steps 3
```

这会先保存第 0 步权重，从空库开始采棋，池达标后共完成 3 次更新。正常结束时可在 `runs/loop-demo/` 找到配置、实验棋谱库、`checkpoints/step-000003.pt` 和 `events.jsonl`。继续使用同一实验的方法见[续采、续训和日志](xiaqi/README.md)。

## 查看已完成的棋局和训练曲线

在宿主机仓库根目录另开终端，每个服务各运行一行。按需替换实验名。可以边训练边看，也可以在训练结束后查看。

```sh
docker compose run --rm -T -p 127.0.0.1:8000:8000 dev python -m xiaqi.viewer loop-demo --host 0.0.0.0
docker compose run --rm -T -p 127.0.0.1:6006:6006 dev tensorboard --host 0.0.0.0 --logdir runs/loop-demo/tensorboard --load_fast=false
```

[复盘页](http://127.0.0.1:8000)显示最近 5 轮抽样局和历轮认输试算。打开 [TensorBoard](http://127.0.0.1:6006) 的 **CUSTOM SCALARS** 查看三个头的分深度损失、标签数和损失贡献。关闭页面或查看服务不会中断采棋或训练。[抽样、逐手字段和认输试算](xiaqi/viewer/README.md) · [曲线与续训](xiaqi/metrics/README.md)

## 从哪里继续读

| 想了解什么 | 入口 |
| --- | --- |
| 从 ROOT 和动作前缀怎样得到策略，实走后怎样换根 | [模型架构](docs/模型架构.md) · [搜索与训练](docs/搜索与训练.md) |
| 一个功能的公开接口、实现和代表性测试在哪里 | [模块索引](docs/模块索引.md) |
| 正式配置怎样选定，缓存的吞吐和显存怎样测 | [实验记录与复现命令](docs/实验记录.md) |
| 有哪些备选设计，当时为什么保留 Decoder ROOT | [点子](docs/点子/README.md) · [困惑](docs/困惑/README.md) · [人机与观战设想](docs/点子/README.md#可选扩展) |
| 怎样修改和交付模块 | [项目开发规则](AGENTS.md) · [开发约定](docs/开发约定.md) |

此前的 AlphaZero 版本保存在 `release/v2`，当时的 9 路训练配置可从 Git 历史读取。MiniZero 子模块提供棋规、搜索和自对弈方面的实现参考。[历史版本与原始记录](docs/实验记录.md#历史版本) · [MiniZero 参考源码](third_party/README.md)
