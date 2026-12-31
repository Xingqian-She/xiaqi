# 训练检查点

训练器在两次完整更新或推理批次之间调用本模块。一个本地文件保存格式版本、模型配置和位置约定、快照标识、全局步数，以及独立的模型段和训练段。1024 字节头部和两段数据分别校验 CRC32，两段用 LibTorch 序列化并核对长度。训练段按注册参数名保存 AdamW 参数组、超参数和实际存在的每参步数、一二阶矩，启用 AMSGrad 时还保存最大二阶矩。[文件接口与状态类型](checkpoint.h) · [读写实现](checkpoint.cpp)

```cpp
#include "training/trainer.h"

void save_and_reopen(xiaqi::Trainer& trainer, const std::filesystem::path& path) {
    auto saved = trainer.save_checkpoint(path);
    xiaqi::Trainer collector(trainer.model().config(), trainer.model().device(), {}, 42, trainer.origin());
    collector.load_checkpoint(saved.path, xiaqi::LoadMode::Weights);
    trainer.unload_optimizer_to_disk(saved.path);
    // collector 可用 model() 推理。trainer 的下一次 train_step 自动恢复配套历史。
}
```

| 入口 | 成功后的状态 |
| --- | --- |
| `save_checkpoint(path)` | 按需创建目标目录，在同目录写独占临时文件，刷新、关闭后原子替换，返回路径、步数和快照标识。第 0 步也保存优化器配置、初始采样状态和版本。 |
| `load_checkpoint(path, Weights)` | 仅读取模型段，以检查点步数进入推理态。训练或请求完整保存会抛出 `training_state_required`。 |
| `load_checkpoint(path, Resume)` | 校验新模型和具名 CPU 历史后一并切换，首次训练时绑定到当前设备上的参数。 |
| `unload_optimizer_to_disk(path)` | 完整保存成功后释放设备和主存中的优化器状态，保留当前模型及配套恢复点。无历史时返回空。 |

写失败抛 `CheckpointSaveError`，包含原因和最近成功保存的路径。旧目标文件仍可读取，训练器可用当前状态继续更新。自动接回按快照标识、步数和配置检查身份，同步数的其他模型须显式加载。`Trainer` 持有采样随机数，经验池由引擎按持久 ID 回填。[训练器接口](../training/trainer.h) · [格式与独立读取测试](checkpoint_test.cpp) · [同批恢复和部分写入失败测试](../training/trainer_checkpoint_test.cpp)

完整续训按参数名恢复 AdamW 分组、实际步数和两阶矩。组内身份向量 S、ROOT 和 CLS 归入零衰减组。H₀、动力学 K/V、Z 和临时预测棋盘均不入盘。按根目录说明构建后，用 CTest 标签 `checkpoint` 运行文件级测试，`training` 和 `training_cuda` 覆盖同批续训。[CPU 与 CUDA 共用的逐项对照](../training/checkpoint_test_cases.h)

## 文件格式与发布

完整快照与纯权重都使用 `XIAQI-7`，模型段保存表征、动力学、预测、逐点策略、pass 和价值参数。头部记录行优先、CLS 特殊相位、分组 ROOT 深度 0 和 [ModelConfig](../model/model.h) 的全部规格。先验头部校验和与版本，再验规格和区段长度。两个入口均拒绝旧 `XIAQI-6`，不替换正在使用的模型。[旧格式与失败后续训](../engine/protocol_test.py)

- 文件头包含实验 ID、配置摘要、权重版本、快照 ID、全局步、训练所见 `game_id` 及成功的计划内更新数 `plan_steps`。后者不超过全局步，纯训练的额外更新只计入全局步。同一步数可能来自不同权重。[恢复时](../../xiaqi/dispatch.py)按版本和计划位置核对采集批次。
- 完整训练段保存 `mt19937_64` 状态及具名 AdamW 历史。各组保存目标学习率、预热步数和最近实际值。第 15 步用 30 步预热续训，下一步用 `base_lr × 16/30`。恢复时检查模型参数及矩的类型、形状与有限性，按需将主存历史绑定到设备。
- `write_weights` 写独立格式标志，仅保存模型段和来源。`Weights` 模式也可加载完整文件，但跳过训练段。训练段完整性用 `Resume` 检查。
- 临时文件刷新并同步后，`verify_checkpoint` 按块回读。完整快照改名发布。纯权重通过同目录硬链接原子发布，再清理临时名，目标已存在或文件系统不支持硬链接时失败。引擎产出的完整候选由 [Python 发布](../../xiaqi/checkpoints.py)，归档和手动恢复规则见[运行手册](../../xiaqi/README.md#实验目录与续训)。直接调用 C++ 不会切换默认索引。
