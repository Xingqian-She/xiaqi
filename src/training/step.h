#pragma once

#include "training/loss.h"
#include <span>

namespace xiaqi {

/// 一个尺寸在一次更新中的采样和分块参数。
struct StepOptions {
    int64_t batch_size = 4096;
    int unroll = 5;  ///< 允许 0，表示只监督 ROOT。
    int64_t mini_batch_size = 32;
    int64_t min_policy_visits = 1;  ///< 本池的策略访问门槛，不影响胜负掩码。

    /// 要求正批量、正分块且整除，展开深度非负，策略门槛为正。无效时抛 invalid_argument。
    void validate() const;
};

struct PoolBatch {
    BoardSize board_size;
    StepOptions options;
};

struct PoolDeficit {
    BoardSize board_size;
    int64_t window_count;
    int64_t required_windows;  ///< 开训门槛与本步抽样量的较大值。
};

/// 同步只读检查计划，按请求顺序返回起点不足的池，空结果表示可以抽齐。只检查列出的池。
/// 空计划、重复或未配置的尺寸、非法选项、抽样量超过容量目标均抛 invalid_argument，即使其他池未就绪。
std::vector<PoolDeficit> training_deficits(const ReplayPools& pools, std::span<const PoolBatch> plan);

/// 一个已持有的 CPU 批次及其分块大小。调用方保持批次和其中的张量在整个同步调用期间有效且不变。
struct BatchView {
    const TrainingBatch& batch;
    int64_t mini_batch_size;
};

/// 按给定顺序对一组不同尺寸的批次反向，允许各自的 B、K 和分块大小不同。每个分块须整除本批 B。
/// 先清除旧梯度，切换到训练模式（调用后不切回）。全步按各头总有效数归一，
/// 返回全步和分尺寸损失，保留裁剪前梯度。不更新参数。
/// 空列表、尺寸重复、无效批次或全步两头均无标签抛 invalid_argument。校验或反向异常时清空梯度。
TrainMetrics backward_batches(PolicyValueModel& model, std::span<const BatchView> batches);

/// 等价于只传一个 BatchView 的 backward_batches。同步借用 CPU 批次。
TrainMetrics backward_batch(PolicyValueModel& model, const TrainingBatch& batch, int64_t mini_batch_size);

}  // namespace xiaqi
