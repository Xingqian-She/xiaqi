# TensorBoard 训练指标

`mixed` 和 `train` 每完成一次更新自动写到 `runs/<实验名>/tensorboard/`。启动面板与运行训练彼此独立，纯采棋不会创建事件文件。先按[运行手册](../README.md)跑一次混合实验，再在宿主机仓库根目录运行以下命令。

```sh
python launch.py tensorboard loop-demo
```

浏览器打开 [http://127.0.0.1:6006](http://127.0.0.1:6006)。对比不同实验时可另开终端指定 `--port 6007`。

## 先看哪几张图

在 **CUSTOM SCALARS** 中打开 `loss`，两张图分别对应策略和胜负。各条线从 `d00_ROOT` 到 `dNN`。布局按深度标签匹配，计划从短展开切到长展开时，新深度自动加入同一张图。首训 `unroll=5`，每张图最多六条线。深度 0 为训练窗口起点，深度 1 表示已经走完窗口第一手，依此类推。它与这盘棋走到第几手、搜索树探到多深、重编码段数分别计数。[训练窗口示例](../../src/training_window/README.md#四手棋的深度与回传)

举例说，窗口从第 37 手落子前开始。深度 0 预测第 37 手前的局面，深度 2 预测第 39 手前的局面。如果第 38 手结束对局，深度 2 仍有胜负标签，已无下一手的策略标签。右侧填充没有任何有效标签。

| 曲线 | 适合回答的问题 |
| --- | --- |
| `loss/total` 和 `loss/{policy,value}/full` | 总目标和各项的整批有效均值是否一起改善 |
| `loss/<头>/dNN` | 每个有效样本有多难。策略用交叉熵，胜负用 MSE。见[训练标签](../../docs/搜索与训练.md#从棋谱到训练标签) |
| `labels/<头>/{full,dNN}` | 整批或该深度有多少标签。首训根访问数达到 600 才监督策略，胜负监督包含终局 |
| `contribution/<头>/dNN` | 该项占本步总损失多少，用于分清平均损失大和有效样本多。它没有测量梯度大小 |
| `optimizer/{learning_rate,gradient_norm,clipped}` | 实际学习率、裁剪前全局梯度范数、本步是否裁剪（0 或 1） |
| `cuda/peak_allocated_bytes`、`cuda/peak_reserved_bytes` | CUDA 整次更新的分配和保留峰值（字节） |

`labels` 与 `contribution` 也有分头多曲线图。若某深度标签数为 0，只记录计数，不给损失和贡献补零。若有标签且损失恰为零则保留真实的 0。TensorBoard 可能连起前后有效点，判断缺测时请一起看计数。核对单步读数时可把平滑调到 0。

整头均值直接来自 [C++ TrainMetrics](../../src/training/loss.h)，同一步每个深度的贡献为 `头权重 × 该深度有效数 / 该头整批有效数 × 该深度均值`。权重由引擎随 [train_metrics](../../src/engine/协议.md#训练与指标) 发送，策略和胜负各为 1。把所有头、所有有效深度的贡献相加，就得到总损失，允许浮点舍入误差。

## 续训和故障

同一实验沿用同一目录，横轴取每次更新完成后的 `model_step`。从文件内第 S 步恢复时，首条新训练事件打开写入器，设置 `purge_step=S+1`。例如断电前写到 122，只保存到 120，续训保留 120 及以前的点，隐藏旧 121、122，从新 121 接上。启动器传入 `--load_fast=false`，使用按重启标记读取的加载器。不同实验使用不同目录。

[TrainingWriter](writer.py) 首次遇到训练事件才启动后台线程，队列最多 512 条事件，定期刷新，保存检查点后请求刷新，正常退出时排空并关闭。队列满或写入失败时报告告警，训练继续，可交叉查看独立写入的 [events.jsonl](../README.md#读取实验日志)。训练曲线不包含单局棋盘和逐手搜索。

[标量映射和续训回读测试](writer_test.py) · [混合训练与续训集成测试](../viewer/viewer_test.py) · [总损失实现](../../src/training/loss.cpp)

```sh
docker compose run --rm -T dev ctest --test-dir build -L '^observation$' --output-on-failure
```
