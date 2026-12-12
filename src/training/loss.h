#pragma once

#include "model/model.h"
#include "replay_buffer/replay_buffer.h"
#include <array>

namespace xiaqi {

enum Head { Policy, Value, Score, HeadCount };
/// 总损失中每头全批均值的权重，分深度损失贡献也按同一权重分摊。
inline constexpr std::array<double, HeadCount> kLossWeights{1., 1., .1};
struct LabelCounts {
    std::array<int64_t, HeadCount> total{};
    std::array<std::vector<int64_t>, HeadCount> by_depth;
};

/// 校验 CPU TrainingBatch 的张量形状、dtype 与有效长度，跨 B 行求三个掩码的计数。
/// 输入同步借用，格式错误抛 invalid_argument。
LabelCounts count_labels(const TrainingBatch& batch);

struct RowLoss {
    torch::Tensor loss;  ///< 当前块对整批均值的贡献，模型设备上的标量。全空时未定义。
    torch::Tensor sums;  ///< 脱离图的 CPU float64 [4,L]，依次为三头损失和、分差绝对误差和（目）。
};

/// predictions 对应 batch 从 first 开始的 count 行。full_counts 来自同一完整批次。
/// 仅移动这些行的标签，以整批各头计数为分母。空头与计算图断开。行或输出不匹配抛 invalid_argument。
RowLoss loss_for_rows(const ModelOutput& predictions, const TrainingBatch& batch, int64_t first,
                      int64_t count, const LabelCounts& full_counts);

struct LossMean { int64_t count = 0; double mean = 0; };
struct HeadMetrics {
    LossMean full;
    std::vector<LossMean> by_depth;  ///< 从 ROOT 开始，空项为 {0,0}。
};
struct TrainMetrics {
    int64_t model_step = 0;
    double learning_rate = 0;  ///< 本次完整更新第一组实际 LR，仅反向时为零。
    double total_loss = 0;
    std::array<HeadMetrics, HeadCount> heads;
    std::optional<double> score_mae_points;
    double gradient_norm = 0;        ///< 裁剪前全模型 L2 范数。
    bool clipped = false;
};

/// 合计各块的 RowLoss::sums 后按有效计数生成全批和逐深度均值。分差 Huber 按原权重前记录。
TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums);

}  // namespace xiaqi
