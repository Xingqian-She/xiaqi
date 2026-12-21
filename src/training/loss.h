#pragma once

#include "model/model.h"
#include "replay_buffer/replay_buffer.h"
#include <array>
#include <optional>

namespace xiaqi {

enum Head { Policy, Value, HeadCount };
inline constexpr std::array<const char*, HeadCount> kLossNames{"policy", "value"};
/// 全步、各池和逐深度统计使用相同的损失权重。
inline constexpr std::array<double, HeadCount> kLossWeights{1., 1.};

struct LabelCounts {
    std::array<int64_t, HeadCount> total{};
    std::array<std::vector<int64_t>, HeadCount> by_depth;

    /// 累加另一批的有效数，按 ROOT 对齐到较长的 K+1。较短批次缺少的深度贡献零。
    void add(const LabelCounts& batch);
};

/// 按 batch.board_size 校验 CPU TrainingBatch 的张量形状、dtype 与有效长度，按深度和整批统计策略与胜负的有效标签数。
/// 仅检查启用的标签。深度不得超过本行动作长度，策略为非负有限分布（和与 1 误差至多 1e-6），
/// 胜负为 -1、0 或 1。同步借用，格式或数值错误抛 invalid_argument。
LabelCounts count_labels(const TrainingBatch& batch);

struct RowLoss {
    torch::Tensor loss;  ///< 当前块对全步损失的贡献，模型设备上的标量。全空时未定义。
    torch::Tensor sums;  ///< 脱离图的 CPU float64 [HeadCount,L]，每个头各深度的损失和。
};

/// predictions 对应 batch 从 first 开始的 count 行，策略宽度须为本批 N²+1。full_counts 为本步所有批次的总计。
/// 仅移动这些行的标签，以全步各头计数为分母。块内空头与计算图断开。行或输出不匹配抛 invalid_argument。
RowLoss loss_for_rows(const ModelOutput& predictions, const TrainingBatch& batch,
                      int64_t first, int64_t count, const LabelCounts& full_counts);

struct LossMean { int64_t count = 0; double mean = 0; };
struct HeadMetrics {
    LossMean full;
    std::vector<LossMean> by_depth;  ///< 从 ROOT 开始，空项为 {0,0}。
};
/// 单个尺寸的统计以该池自己的有效数为分母，不直接相加。深度范围为该池的 0..K。
struct BatchMetrics {
    BoardSize board_size;
    int64_t batch_size, mini_batch_size;
    double total_loss;
    std::array<HeadMetrics, HeadCount> heads;
    std::optional<int64_t> min_policy_visits;  ///< 从池抽样时的实际门槛，外部固定批次未提供。
};
struct TrainMetrics {
    int64_t model_step = 0;
    double learning_rate = 0;  ///< 本次完整更新第一组实际 LR，仅反向时为零。
    double total_loss = 0;
    std::array<HeadMetrics, HeadCount> heads;  ///< 全步按各头有效数平均，深度范围为 0..max(K)。
    std::vector<BatchMetrics> batches;  ///< 按执行顺序，每个参与尺寸一项。仅汇总损失时为空。
    double gradient_norm = 0;        ///< 裁剪前全模型 L2 范数。
    std::optional<int64_t> peak_allocated_bytes, peak_reserved_bytes;  ///< CUDA 整次更新峰值。
    bool clipped = false;
};

/// 合计各块的 RowLoss::sums 后按有效计数生成全批和逐深度均值。各项均为加权前均值，无标签项的计数和均值为零。
TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums);

}  // namespace xiaqi
