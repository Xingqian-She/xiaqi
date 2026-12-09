# xiaqi

9×9 围棋 Transformer MuZero 项目。当前可用 Python 启动只训练实验，向 PostgreSQL 提交棋谱，通过常驻 C++/LibTorch 引擎训练、保存和续训。引擎管理在线模型、优化器和经验池。后续步骤接入自对弈、同机交替运行和浏览器观战。

## 构建和测试

在仓库根目录运行以下命令。Docker 使用 Linux 容器并向 `dev` 服务传入 NVIDIA GPU。开发镜像固定为 PyTorch 2.13.0、CUDA 13.2 的 devel 版本，CMake 从容器内的 PyTorch 获取 LibTorch 路径。

```sh
docker compose build dev
docker compose run --rm -T dev cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
docker compose run --rm -T dev cmake --build build --parallel 2
docker compose run --rm -T dev ctest --test-dir build --output-on-failure
```

Docker Hub 连接超时时，可将第一行换成 `docker compose build --build-arg PYTORCH_REGISTRY=ghcr.io dev`，从 PyTorch 官方 GHCR 获取相同版本。

CTest 可用 `-L` 单独运行 `go_env`、`go_observation`、`game_record`、`game_replay`、`training_window`、`replay_buffer`、`mcts`、`search_move`、`model`、`training`、`checkpoint`、`step4_cuda`、`step5` 或 `libtorch`。完整验收包含真实 CUDA 更新与恢复、PostgreSQL 棋谱回填和前台 Ctrl+C 续训。[围棋环境](src/go_env/README.md) · [LibTorch 验证](tests/libtorch/README.md) · [只训练验收](xiaqi/run_test.py)

核对训练数据可先读[四手棋的策略、胜负与分差标签](src/training_window/README.md)，再读[经验池的八对称采样与逐行复核](src/replay_buffer/README.md)。

第 4 步的 C++ 库支持同权重的 9、13、19 路模型前向，`prepare_root` 可供同根多个前缀复用空间策略 K。棋规、经验池、只训练与续训按 9 路联调。[模型与根记忆](src/model/README.md) · [单步训练](src/training/README.md) · [检查点](src/checkpoint/README.md)

## 只训练与续训

在开发容器的 `/workspace` 运行 `python -m xiaqi new demo --config xiaqi/configs/small.toml` 可新建 CPU 小模型、第 0 步检查点和实验专用 PostgreSQL 库。提交已知棋谱后，`python -m xiaqi resume demo --steps 3` 会从原库回填并新增 3 个更新。第一次前台 Ctrl+C 会完成当前步并保存。配置、正式检查点、数据库和 `events.jsonl` 均保存在 `runs/demo/`。[可复制的双停棋谱与启动示例](xiaqi/README.md) · [C++ 子进程命令](src/engine/README.md) · [第 5 步验收](<MuZero 相关文档/施工顺序.md#5-子进程协议和续训>)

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
