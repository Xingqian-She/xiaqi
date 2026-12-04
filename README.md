# xiaqi

9×9 围棋 Transformer MuZero 项目。规划由常驻的 C++/LibTorch 引擎负责自对弈、模型、搜索和训练，Python 负责总调度、棋谱入库和日志，浏览器用于观战。

## 开发文档

| 内容 | 文档 |
| --- | --- |
| 首版棋规、输入、模型结构和训练目标 | [开发规划](<MuZero 相关文档/开发规划.md>) |
| 分步实施、模块目录、审阅方式和测试 | [施工顺序](<MuZero 相关文档/施工顺序.md>) |
| 引擎命令、续训、中断保存和人机对弈 | [C++ 引擎与调度](<MuZero 相关文档/C++ 引擎与调度.md>) |
| PUCT、价值回传、换根和分支 KV Cache | [搜索树与 PUCT](<MuZero 相关文档/搜索树与 PUCT.md>) |
| PostgreSQL 棋谱表、逐手文本和回填 | [棋谱数据库](<MuZero 相关文档/棋谱数据库.md>) |
| 浏览器自对弈观战和训练指标 | [观战与训练日志](<MuZero 相关文档/观战与训练日志.md>) |

[MiniZero](third_party/README.md) 子模块保留为实现参考。前一版 AlphaZero 的源码、说明及训练配置可在 Git 提交 `23df6c5` 或者分支 `release/v2` 中查阅。
