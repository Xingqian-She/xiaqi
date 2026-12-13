# 一次完整训练更新

`Trainer::sample_and_train` 从池中无放回采一次、为每行开启八对称，并调用 `train_step`。`Trainer::train_step(batch, mini_batch_size)` 接受已持有的同一份 CPU 批次，适合固定数据的更新与续训对照。成功返回一条 `TrainMetrics`。[训练器契约](trainer.h) · [更新顺序](trainer.cpp) · [批次字段和采样](../replay_buffer/replay_buffer.h)

```cpp
#include "training/trainer.h"
#include <array>

xiaqi::TrainMetrics first_update() {
    xiaqi::ReplayBuffer pool({.target_windows=2, .min_train_windows=2});
    pool.add_games(std::array{xiaqi::GameRecord{.game_id=1, .move_count=2, .black_result=-1,
                                                .record_text="81 81:100\n81"}});
    torch::manual_seed(42);
    xiaqi::Trainer trainer({.width=32, .heads=4, .ffn_width=64, .encoder_layers=2, .decoder_layers=2}, torch::kCPU, {}, 42);
    return trainer.sample_and_train(pool, {.batch_size=2, .unroll=3, .mini_batch_size=1});
}
```

这个调用返回第 1 步的指标。根观测、动作、长度和目标按行送到模型设备。每块每项的损失之和除以**整批**该项的有效数。策略交叉熵和胜负 MSE 权重各为 1。四项分差损失共用 `score_mask`，`score_pdf、score_cdf、score_mean、score_stdev` 权重依次为 0.02、0.05、0.02、0.05。`score_distribution` 共享标签映射、概率损失和脱离梯度图的分布矩。均值从终局净分学习，标准差拟合分布的标准差。按深度汇总原始损失与计数，空项均为零。MAE、RMSE、平均预测标准差及两头均值和标准差的平均绝对差以目记录，无计分时省略。[监督与梯度公式](../../docs/搜索与训练.md#从棋谱到训练标签) · [损失接口和指标类型](loss.h) · [损失实现](loss.cpp) · [四手棋手算](loss_test.cpp)

真实采样的每行至少有 ROOT 的胜负标签。固定批次入口也允许某个头整批无监督。手工构造的批次若三项掩码全空，训练器抛出 `invalid_argument`。

损失计算、整批统计及传给 Python 的 `weight` 共用 [kLossWeights](loss.h)。[TensorBoard 写入器](../../xiaqi/metrics/README.md) 复用 `full` 和 `by_depth`。当某个深度缺少有效标签时，保留计数 0、跳过均值，避免误读为损失降到了 0。[事件编码](../engine/protocol.cpp) · [权重和空项回读](../../xiaqi/metrics/writer_test.py)

一整批共享一次梯度清除、全局裁剪和 AdamW 更新。策略 Q/K 矩阵参与衰减，`policy.gain_raw` 为零衰减标量。同一整批缺少某头的监督时，该头的所有专属参数保留未定义梯度，参数值、步数及两阶矩一起暂停。训练器在完整步之间管理设备上的优化器、具名 CPU 暂存或磁盘恢复点。`stage_optimizer_cpu()` 后可借用同一模型推理，下次训练自动接回。[参数分组与迁移](adamw_state.cpp) · [整批和分块对照](trainer_test.cpp) · [衰减和裁剪手算](adamw_state_test.cpp) · [检查点与加载模式](../checkpoint/README.md)

用 CTest 标签 `training` 检查 CPU 更新与故障恢复。标签 `training_cuda` 需要真实 GPU，运行同批续训比较并核对模型、梯度和 AdamW 矩所在设备。[CPU 恢复用例](trainer_checkpoint_test.cpp) · [CUDA 用例](training_cuda_test.cpp)

## 采样和更新提交

`Trainer` 构造参数 `seed` 初始化独立采样器。每步借用有序的 [ReplayBuffer](../replay_buffer/README.md)，在随机状态的副本上无放回抽窗口和八对称。成功更新后一起提交状态、`TrainingProgress` 和新权重身份。固定批次 `train_step` 不消耗采样器。AdamW 之前失败清梯度，AdamW 改写或更新后的参数及动量有限性检查失败进入 `FailedUpdate`，禁止借用模型和保存，须从完整文件恢复。[连续五步与逐步重启对照](trainer_checkpoint_test.cpp) · [过拟合和日志故障](../engine/protocol_test.py)

## Linear Warmup 与策略门槛

首训每个达标轮更新 6 次，预热取前 5 个达标轮，共 **30 次优化器更新**。每步 4096 个窗口分 128 个 mini-batch，预热共采样 122,880 个窗口。准备采棋、池未就绪和梯度累积期间均保留原步数。令 `t = model_step + 1`，AdamW 在更新前使用 `base_lr × min(t / warmup_steps, 1)`。第 1、15、30 步分别约为 `6.667e-6`、`1e-4`、`2e-4`，此后保持 `2e-4`。配置缺省或显式设为 0 时始终用组内原学习率。指标中的 `learning_rate` 记录本步实际使用的首组学习率。[学习率函数](../checkpoint/checkpoint.h) · [更新及恢复测试](trainer_checkpoint_test.cpp)

混合 100/600 预算下，经验池仍以所有落子前的起点计数。仅访问数之和达到 600 的位置监督策略头。整批有标签时，每个有策略标签的分块使用整批策略计数作分母。某分块没有标签时直接跳过该项。整批均无标签时策略 Q、K 和增益梯度保持 undefined，参数、衰减、AdamW 参数步和两阶矩全部暂停，有监督的胜负、分差及共享参数继续更新。下一次策略标签出现时，参数从自身的 AdamW 步数接续，学习率按当前全局更新取值。[无策略块与全快搜计分批](trainer_test.cpp) · [从真实棋谱逐项核对标签](../../xiaqi/collection_test.py)
