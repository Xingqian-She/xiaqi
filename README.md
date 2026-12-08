# xiaqi

9×9 围棋 Transformer MuZero 项目。首版规划由 Python 选择只采集、只训练或同机交替运行，负责棋谱入库和日志。常驻 C++/LibTorch 引擎执行自对弈和训练，管理模型、优化器和经验池。浏览器用于观战。

## 构建和测试

在仓库根目录运行以下命令。Docker 使用 Linux 容器并向 `dev` 服务传入 NVIDIA GPU。开发镜像固定为 PyTorch 2.13.0、CUDA 13.2 的 devel 版本，CMake 从容器内的 PyTorch 获取 LibTorch 路径。

```sh
docker compose build dev
docker compose run --rm -T dev cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
docker compose run --rm -T dev cmake --build build --parallel 2
docker compose run --rm -T dev ctest --test-dir build --output-on-failure
```

Docker Hub 连接超时时，可将第一行换成 `docker compose build --build-arg PYTORCH_REGISTRY=ghcr.io dev`，从 PyTorch 官方 GHCR 获取相同版本。

CTest 可用 `-L` 单独运行 `go_env`、`go_observation`、`game_record`、`game_replay`、`training_window`、`replay_buffer`、`mcts`、`search_move`、`model`、`training`、`checkpoint`、`step4_cuda` 或 `libtorch`。完整验收包含真实 CUDA 设备上的前向、反向、AdamW 更新及恢复。[围棋环境](src/go_env/README.md) · [根观测](src/go_observation/README.md) · [LibTorch 验证](tests/libtorch/README.md)

核对训练数据可先读[四手棋的策略、胜负与分差标签](src/training_window/README.md)，再读[经验池的八对称采样与逐行复核](src/replay_buffer/README.md)。

第 4 步的 C++ 库支持同一模型的整段前向、从池采样或从指定批次训练一步，以及只读推理权重和完整续训。[模型与根记忆](src/model/README.md) · [单步训练](src/training/README.md) · [检查点](src/checkpoint/README.md)

第 5 步规划用 Python 按实验名新建、续最新一步或显式选择本地检查点，同一目录长期保存模型和棋谱库。第一次前台 Ctrl+C 走保存退出流程，意外中断后从完整检查点和已提交棋谱恢复。[实验目录与启动](<MuZero 相关文档/C++ 引擎与调度.md#实验目录与启动>) · [中断与保存](<MuZero 相关文档/C++ 引擎与调度.md#中断与保存>) · [第 5 步验收](<MuZero 相关文档/施工顺序.md#5-子进程协议和续训>)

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
