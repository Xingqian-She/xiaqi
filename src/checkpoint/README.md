# 训练检查点

训练器在两次完整更新或推理批次之间调用本模块。一个本地文件保存格式版本、模型配置和位置约定、快照标识、全局步数，以及独立的模型段和训练段。两段分别用 LibTorch 序列化并校验长度和 CRC32。训练段按注册参数名保存 AdamW 参数组、超参数和实际存在的每参步数、一二阶矩，启用 AMSGrad 时还保存最大二阶矩。[文件接口与状态类型](checkpoint.h) · [读写实现](checkpoint.cpp)

```cpp
#include "training/trainer.h"

void save_and_reopen(xiaqi::Trainer& trainer, const std::filesystem::path& path) {
    auto saved = trainer.save_checkpoint(path);
    xiaqi::Trainer collector(trainer.model().config(), trainer.model().device());
    collector.load_checkpoint(saved.path, xiaqi::LoadMode::Weights);
    trainer.unload_optimizer_to_disk(saved.path);
    // collector 可用 model() 推理。trainer 的下一次 train_step 自动恢复配套历史。
}
```

| 入口 | 成功后的状态 |
| --- | --- |
| `save_checkpoint(path)` | 按需创建目标目录，在同目录写独占临时文件，刷新、关闭后原子替换，返回路径、步数和快照标识。第 0 步也可保存优化器配置。 |
| `load_checkpoint(path, Weights)` | 仅读取模型段，以检查点步数进入推理态。训练或请求完整保存会抛出 `training_state_required`。 |
| `load_checkpoint(path, Resume)` | 校验新模型和具名 CPU 历史后一并切换，首次训练时绑定到当前设备上的参数。 |
| `unload_optimizer_to_disk(path)` | 完整保存成功后释放设备和主存中的优化器状态，保留当前模型及配套恢复点。无历史时返回空。 |

写失败抛 `CheckpointSaveError`，包含原因和最近成功保存的路径。旧目标文件仍可读取，训练器可用当前状态继续更新。自动接回按快照标识、步数和配置检查身份，同步数的其他模型须显式加载。经验池和采样随机数由调用方管理。[训练器接口](../training/trainer.h) · [格式与独立读取测试](checkpoint_test.cpp) · [同批恢复和部分写入失败测试](../training/trainer_checkpoint_test.cpp)

首版文件按名保存空间策略的两块投影及零维 FP32 参数 `policy.gain_raw`。权重恢复后从实际根记忆重新计算策略 K。完整续训还恢复增益的零衰减分组、实际步数和两阶矩。按根目录说明构建后，用 CTest 标签 `checkpoint` 运行文件级测试，`training` 和 `step4_cuda` 覆盖同批续训。[CPU 与 CUDA 共用的逐项对照](../training/checkpoint_test_cases.h)

含预热的 v2 训练段为每个 AdamW 组保存目标学习率、`warmup_steps` 和最近实际学习率，第 0 步记录配置值。读取时核对组学习率与文件内全局步数。第 15 步原档以 30 步预热续训时，下一步使用 `base_lr × 16/30`。CPU 暂存、磁盘卸载和完整重开都沿用文件中的计划。原 v1 文件按原组学习率、零预热解读，恒定学习率的实验仍可写 v1。只读权重加载跳过训练段反序列化。[格式实现](checkpoint.cpp) · [跨预热边界与旧档回归](../training/trainer_checkpoint_test.cpp)
