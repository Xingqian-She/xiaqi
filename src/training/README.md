# 一次完整训练更新

`Trainer::sample_and_train` 从所选的每个池无放回采一次、为每行开启八对称，按计划顺序累积梯度。所有尺寸共享一次全局裁剪和一次 AdamW 更新，成功返回一条 `TrainMetrics`。[训练器契约](trainer.h) · [采样和更新](trainer.cpp) · [联合反向](step.cpp) · [引擎请求](../engine/协议.md#训练与指标)

## 多个尺寸完成一次更新

下面的 `pools` 已按尺寸[导入棋谱](../replay_buffer/README.md#多个尺寸共用棋谱库)，两个池均已就绪且各有至少 4 个起点。传入一个 `PoolBatch` 就能只训练其中一个尺寸。

```cpp
using namespace xiaqi;
const std::array plan{
    PoolBatch{kBoard9, {.batch_size=4, .unroll=5, .mini_batch_size=2, .min_policy_visits=600}},
    PoolBatch{BoardSize{19}, {.batch_size=4, .unroll=2, .mini_batch_size=1, .min_policy_visits=300}},
};
auto metrics = trainer.sample_and_train(pools, plan);
```

每个尺寸保留自己的 `[B,18,N,N]` 观测、`[B,K]` 动作和 `[B,K+1,N²+1]` 策略目标。例中先做 2 次 9 路反向，再做 4 次 19 路反向，期间使用同一版参数。展开长度 K 只影响训练窗口，设为 0 时只监督 ROOT。[展开和终局掩码](../training_window/README.md) · [搜索重编码](../../docs/搜索与训练.md)

**每个头分别按全步有效标签数平均。** 如果 8 个窗口都足够长且每个位置都有监督，9 路为每个头提供 24 个标签，19 路提供 12 个。每块分别累加策略损失和胜负损失，各除以 36 再相加。遇到短局或策略访问数不足时，根据掩码重算两个分母。只改分块大小不改变训练权重。

`metrics.batches` 按计划顺序给出每池自己的均值和计数。`metrics.heads` 逐深度累加各池的损失总和及有效数，长度为 `max(K)+1`。上例中两头的逐深度有效数均为 `[8,8,8,4,4,4]`，深度 3 至 5 只有 9 路有贡献。

调用 [training_deficits](step.h) 可以提前查询各池缺口。计划非法会抛出 `invalid_argument`，缺起点时 `sample_and_train` 抛出 `logic_error`。已有固定 CPU 批次时，按序传入 `BatchView{batch, mini_batch_size}`，用 `backward_batches` 保留裁剪前梯度，或用 `Trainer::train_step` 执行一次完整更新。[手算损失、独立梯度对照与失败重试](joint_step_test.cpp)

## 单池调用

```cpp
#include "training/trainer.h"
#include <array>

xiaqi::TrainMetrics first_update() {
    xiaqi::ReplayBuffer pool(xiaqi::kBoard9, {.target_windows=2, .min_train_windows=2});
    pool.add_games(std::array{xiaqi::GameRecord{.game_id=1, .rules={xiaqi::kBoard9}, .move_count=2, .black_result=-1,
                                                .record_text="81 81:100\n81"}});
    torch::manual_seed(42);
    xiaqi::Trainer trainer({.width=32, .heads=4, .ffn_width=64, .representation_layers=2,
                            .dynamics_layers=2, .prediction_layers=2, .latent_tokens=2, .value_hidden_dim=16,
                            .board_rope_base=100, .depth_rope_base=256}, torch::kCPU, {}, 42);
    return trainer.sample_and_train(pool, {.batch_size=2, .unroll=3, .mini_batch_size=1});
}
```

这个调用返回第 1 步的指标。策略使用交叉熵，胜负使用均方误差，权重各为 1。每个分块只取有效位置，分别除以**整批**对应头的有效标签数。各块的梯度相加，与整批反向一致。[标签与掩码](../../docs/搜索与训练.md#从棋谱到训练标签) · [损失契约](loss.h) · [实现](loss.cpp) · [四手棋手算](loss_test.cpp)

`count_labels` 根据 `batch.board_size` 校验根观测 `[B,18,N,N]` 和策略目标 `[B,K+1,N²+1]`，统计时只读掩码开启的位置，拒绝越过有效前缀的标签、无效策略分布及非胜和负的目标值。深度等于有效动作数时仍可监督，是否为终局由窗口决定。`loss_for_rows` 校验分块 logits 的宽度。检查失败时本步终止，不推进参数或模型步数。[六种宽度的损失对照](loss_test.cpp) · [错误批次与重试](trainer_test.cpp)

[StepOptions::validate()](step.h) 同时服务引擎配置和训练入口。分块大小必须整除本池批量。全步可以只有一个头有监督，两项掩码全空时抛出 `invalid_argument`。真实采样每行至少有 ROOT 的胜负标签。[入口与失败行为](trainer.h)

损失计算、整批统计及传给 Python 的 `weight` 共用 [kLossWeights](loss.h)。[TensorBoard 写入器](../../xiaqi/metrics/README.md) 复用 `full` 和 `by_depth`。当某个深度缺少有效标签时，保留计数 0、跳过均值，避免误读为损失降到了 0。[事件编码](../engine/protocol.cpp) · [权重和空项回读](../../xiaqi/metrics/writer_test.py)

每个行分块一次读完整个窗口，预测的 H₀ 直连和经 Z 传回 H₀ 的梯度相加。[分开验算两条路径](../model/policy_test.cpp)。AdamW 对线性层和卷积权重做解耦衰减。CLS、ROOT、组内身份向量 S、归一化缩放和 LayerScale 都参与学习，衰减率为零。全步缺少策略标签时，落点和 pass 两个专属权重的梯度保持未定义，参数步数、衰减和两阶矩一起暂停。共享层仍接受胜负监督。

训练器在完整步之间管理设备上的优化器、具名 CPU 暂存或磁盘恢复点。`stage_optimizer_cpu()` 后可借用同一模型推理，下次训练自动接回。[参数分组与迁移](adamw_state.cpp) · [整批和分块对照](trainer_test.cpp) · [衰减和裁剪手算](adamw_state_test.cpp) · [检查点与加载模式](../checkpoint/README.md)

用 CTest 标签 `training` 检查 CPU 更新与故障恢复。标签 `training_cuda` 需要真实 GPU，运行同批续训比较并核对模型、梯度和 AdamW 矩所在设备。[CPU 恢复用例](trainer_checkpoint_test.cpp) · [CUDA 用例](training_cuda_test.cpp)

## 采样和更新提交

`Trainer` 构造参数 `seed` 初始化独立采样器。每步只复制一次采样状态，按计划顺序从每个 [ReplayBuffer](../replay_buffer/README.md) 先抽起点再抽八对称。全部成功后一起提交采样状态、`TrainingProgress` 和新权重身份。进度包含更新前可见的全库最大棋谱 ID（含未抽取的尺寸）与计划内累计更新数，约束见[引擎协议](../engine/协议.md#训练与指标)。省略进度与固定批次 `train_step` 都保留原进度。固定批次不消耗采样器。

若后一个池在反向前失败，前面累积的梯度一起清除。保持池内容和顺序不变，重试能抽到相同起点和八对称。AdamW 改写或更新后的参数及动量有限性检查失败时进入 `FailedUpdate`，禁止借用模型和保存，须从完整文件恢复。[多池重试和续训](joint_step_test.cpp) · [连续五步与逐步重启对照](trainer_checkpoint_test.cpp)

## Linear Warmup 与策略门槛

首训每个达标轮更新 6 次，预热取前 5 个达标轮，共 **30 次优化器更新**。每步 4096 个窗口分 128 个 mini-batch，预热共采样 122,880 个窗口。准备采棋、池未就绪和梯度累积期间均保留原步数。令 `t = model_step + 1`，AdamW 在更新前使用 `base_lr × min(t / warmup_steps, 1)`。第 1、15、30 步分别约为 `6.667e-6`、`1e-4`、`2e-4`，此后保持 `2e-4`。配置缺省或显式设为 0 时始终用组内原学习率。指标中的 `learning_rate` 记录本步实际使用的首组学习率。[学习率函数](../checkpoint/checkpoint.h) · [更新及恢复测试](trainer_checkpoint_test.cpp)

引擎用[各尺寸的搜索预算](../../xiaqi/README.md#按尺寸配置自对弈)推导本池的默认策略门槛。固定预算取 1，混合预算取该尺寸的慢搜次数。训练请求可逐池指定 `min_policy_visits`，只影响这次请求。C++ 直接构造的 `StepOptions` 默认门槛为 1。某个池没有策略标签时，其他池的策略监督仍然有效。下一次出现策略标签时，落点和 pass 权重从各自的 AdamW 步数接续，学习率按当前全局更新取值。[无策略标签的分块与整批](trainer_test.cpp) · [从真实棋谱逐项核对标签](../../xiaqi/collection_test.py)
