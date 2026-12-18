#pragma once

#include "checkpoint/checkpoint.h"
#include <torch/optim/adamw.h>
#include <span>

namespace xiaqi {

inline constexpr double kMaxGradientNorm = 1.;

/// 为新模型按具名参数角色划分衰减与零衰减组。只生成配置，尚无优化器或矩。
AdamWSnapshot initial_adamw(const PolicyValueModel& model, AdamWSettings options);

/// 在当前参数所在设备建立 AdamW，按名字绑定 CPU 快照，复制矩并保留各参数实际步数。
/// 快照非法抛 invalid_argument。模型及输入快照均可继续使用。
std::unique_ptr<torch::optim::AdamW> restore_adamw(PolicyValueModel& model, const AdamWSnapshot& snapshot, int64_t model_step);

/// 同步复制所有组及矩到独立 CPU 存储。optimizer 须绑定 model。启用预热时传入
/// 与参数组同序的目标配置，同时记录活优化器的实际学习率。省略时各组采用恒定学习率。
AdamWSnapshot snapshot_adamw(const PolicyValueModel& model, const torch::optim::AdamW& optimizer,
                             std::span<const AdamWSettings> schedules = {});

/// 对已定义梯度计算一个全局 L2 范数，超过正上限时统一缩放，返回裁剪前范数。
/// 梯度须同设备且有限。非法上限或非有限范数抛异常，梯度尚未修改。
double clip_global_norm(std::span<const torch::Tensor> parameters, double maximum = kMaxGradientNorm);

/// 在 AdamW 改写后、提交全局步数前检查参数及已分配的矩。非有限数抛异常，须废弃本次模型。
void validate_update(const torch::optim::AdamW& optimizer);

}  // namespace xiaqi
