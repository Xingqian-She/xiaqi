# xiaqi

9×9 围棋 Transformer MuZero 项目。Python 调度同机自对弈、逐盘提交 PostgreSQL、导入经验池和训练。常驻 C++/LibTorch 引擎在同一在线模型上合批搜索与更新，支持只采集、只训练和混合运行。正式首训配置使用分支 KV Cache 和 30 次优化器更新的线性预热。[自对弈入口](src/selfplay/README.md) · [训练与预热](src/training/README.md) · [首训配置](xiaqi/configs/first_train.toml)

## 构建和测试

在仓库根目录运行以下命令。Docker 使用 Linux 容器并向 `dev` 服务传入 NVIDIA GPU。开发镜像固定为 PyTorch 2.13.0、CUDA 13.2 的 devel 版本，CMake 从容器内的 PyTorch 获取 LibTorch 路径。

```sh
docker compose build dev
docker compose run --rm -T dev cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
docker compose run --rm -T dev cmake --build build --parallel 2
docker compose run --rm -T dev ctest --test-dir build --output-on-failure
```

Docker Hub 连接超时时，可将第一行换成 `docker compose build --build-arg PYTORCH_REGISTRY=ghcr.io dev`，从 PyTorch 官方 GHCR 获取相同版本。

CTest 可用 `-L` 单独运行 `go_env`、`go_observation`、`game_record`、`game_replay`、`training_window`、`replay_buffer`、`mcts`、`search_move`、`model`、`training`、`checkpoint`、`step4_cuda`、`step5`、`step6`、`step7` 或 `libtorch`。第 6 步覆盖真实对局、PostgreSQL 和中断恢复，第 7 步逐项比较 CPU/CUDA 的完整前缀和增量前向。[闭环验收](xiaqi/collection_test.py) · [分支与掩码对照](src/model/search_inference_test.cpp)

核对训练数据可先读[四手棋的策略、胜负与分差标签](src/training_window/README.md)，再读[经验池的八对称采样与逐行复核](src/replay_buffer/README.md)。

第 4 步的 C++ 库支持同权重的 9、13、19 路模型前向，`prepare_root` 可供同根多个前缀复用空间策略 K。棋规、经验池、只训练与续训按 9 路联调。[模型与根记忆](src/model/README.md) · [单步训练](src/training/README.md) · [检查点](src/checkpoint/README.md)

## 只训练与续训

在开发容器的 `/workspace` 运行 `python -m xiaqi new demo --config xiaqi/configs/small.toml` 可新建 CPU 小模型、第 0 步检查点和实验专用 PostgreSQL 库。提交已知棋谱后，`python -m xiaqi resume demo --steps 3` 会从原库回填并新增 3 个更新。第一次前台 Ctrl+C 会完成当前步并保存。配置、正式检查点、数据库和 `events.jsonl` 均保存在 `runs/demo/`。[可复制的双停棋谱与启动示例](xiaqi/README.md) · [C++ 子进程命令](src/engine/README.md) · [第 5 步验收](<MuZero 相关文档/施工顺序.md#5-子进程协议和续训>)

## 自对弈与混合运行

在开发容器中可用小模型从空库跑通两轮，再用最后保存的权重采棋。

```sh
OMP_NUM_THREADS=1 python -m xiaqi new loop-demo --config xiaqi/configs/small.toml --mode mixed --steps 3
OMP_NUM_THREADS=1 python -m xiaqi resume loop-demo --mode collect --games 4
```

首训模板默认按轮混合运行，每轮采 160 盘，池达标后最多更新 6 步。`--steps` 表示本次新增的完整更新数。`--games` 表示只采集模式本次总局数。[模式与计时复现](xiaqi/README.md#采集与混合运行) · [按盘复用的分支缓存](src/model/README.md#分支推理与槽位)

## 开发文档

[AGENTS.md](AGENTS.md) 是仓库开发规则入口。

| 内容 | 文档 |
| --- | --- |
| 首版棋规、输入、模型结构和训练目标 | [开发规划](<MuZero 相关文档/开发规划.md>) |
| 分步实施、模块目录、审阅方式和测试 | [施工顺序](<MuZero 相关文档/施工顺序.md>) |
| 按功能或关键词找所属模块 | [模块索引](<MuZero 相关文档/模块索引.md>) |
| 公开接口、复用流程、类与函数的组织 | [编程风格](<MuZero 相关文档/编程风格.md>) |
| 三种单机运行示例、中断保存和人机对弈 | [C++ 引擎与调度](<MuZero 相关文档/C++ 引擎与调度.md>) |
| JSONL 命令与回执、优化器暂存、经验池释放和检查点恢复 | [引擎命令协议](<MuZero 相关文档/引擎命令协议.md>) |
| PUCT、价值回传、换根和分支 KV Cache | [搜索树与 PUCT](<MuZero 相关文档/搜索树与 PUCT.md>) |
| PostgreSQL 棋谱表、逐手文本和回填 | [棋谱数据库](<MuZero 相关文档/棋谱数据库.md>) |
| 浏览器自对弈观战和训练指标 | [观战与训练日志](<MuZero 相关文档/观战与训练日志.md>) |

[MiniZero](third_party/README.md) 子模块保留为实现参考。前一版 AlphaZero 的源码、说明及训练配置可在 Git 提交 `23df6c5` 或者分支 `release/v2` 中查阅。
