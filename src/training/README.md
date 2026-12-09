# 一次完整训练更新

`Trainer::sample_and_train` 从池中无放回采一次、为每行开启八对称，并调用 `train_step`。`Trainer::train_step(batch, mini_batch_size)` 接受已持有的同一份 CPU 批次，适合固定数据的更新与续训对照。成功返回一条 `TrainMetrics`。[训练器契约](trainer.h) · [更新顺序](trainer.cpp) · [批次字段和采样](../replay_buffer/replay_buffer.h)

```cpp
#include "training/trainer.h"
#include <array>

xiaqi::TrainMetrics first_update() {
    xiaqi::ReplayBuffer pool({.target_windows=2, .min_train_windows=2});
    pool.add_games(std::array{xiaqi::GameRecord{.game_id=1, .move_count=2, .black_result=-1,
                                                .record_text="81 81:100\n81"}});
    std::mt19937_64 rng(42);
    xiaqi::Trainer trainer({.width=32, .heads=4, .ffn_width=64, .encoder_layers=2, .decoder_layers=2});
    return trainer.sample_and_train(pool, rng, {.batch_size=2, .unroll=3, .mini_batch_size=1});
}
```

这个调用返回第 1 步的指标。根观测、动作、长度和三个目标按行送到模型设备。每块的各头有效损失之和除以**整批**该头有效数。三头的监督分别为策略交叉熵、胜负 MSE 和分差 Huber，总损失使用权重 1、1、0.1。分差目标以原始双精度目数除以 10 再转 FP32，MAE 以目记录。各深度分别汇总损失与计数，空项均值和计数都为零，分差整批无标签时 MAE 缺省。[损失接口和指标类型](loss.h) · [损失实现](loss.cpp) · [四手棋手算](loss_test.cpp)

真实采样的每行至少有 ROOT 的胜负标签。固定批次入口也允许某个头整批无监督。手工构造的批次若三项掩码全空，训练器抛出 `invalid_argument`。

一整批共享一次梯度清除、全局裁剪和 AdamW 更新。策略 Q/K 矩阵参与衰减，`policy.gain_raw` 为零衰减标量。同一整批缺少某头的监督时，该头的所有专属参数保留未定义梯度，参数值、步数及两阶矩一起暂停。训练器在完整步之间管理设备上的优化器、具名 CPU 暂存或磁盘恢复点。`stage_optimizer_cpu()` 后可借用同一模型推理，下次训练自动接回。[参数分组与迁移](adamw_state.cpp) · [整批和分块对照](trainer_test.cpp) · [衰减和裁剪手算](adamw_state_test.cpp) · [检查点与加载模式](../checkpoint/README.md)

用 CTest 标签 `training` 检查 CPU 更新与故障恢复。标签 `step4_cuda` 需要真实 GPU，运行同批续训比较并核对模型、梯度和 AdamW 矩所在设备。[CPU 恢复用例](trainer_checkpoint_test.cpp) · [CUDA 用例](training_cuda_test.cpp)
