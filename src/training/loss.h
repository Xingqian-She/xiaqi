#pragma once

#include "model/model.h"
#include "replay_buffer/replay_buffer.h"
#include <array>

namespace xiaqi {

enum Head { Policy, Value, ScorePDF, ScoreCDF, ScoreMean, ScoreStdev, HeadCount };
inline constexpr std::array<const char*,HeadCount> kLossNames{
    "policy","value","score_pdf","score_cdf","score_mean","score_stdev"};
enum Diagnostic { AbsoluteError = HeadCount, SquaredError, MeanGap, StdevGap, PredictedStdev, SumRows };
/// 总损失中每头全批均值的权重，分深度损失贡献也按同一权重分摊。
inline constexpr std::array<double, HeadCount> kLossWeights{1., 1., .02, .05, .02, .05};
struct LabelCounts {
    std::array<int64_t, HeadCount> total{};
    std::array<std::vector<int64_t>, HeadCount> by_depth;
};

/// 校验 CPU TrainingBatch 的张量形状、dtype 与有效长度，跨 B 行求三个掩码的计数。
/// 输入同步借用，格式错误抛 invalid_argument。
LabelCounts count_labels(const TrainingBatch& batch);

struct ScoreDistribution {
    torch::Tensor nll, cdf_loss;    ///< FP32 [M]，可反传的逐样本损失。
    torch::Tensor probability;      ///< FP32 [M,2N²+1]，以下均已脱离梯度图。
    torch::Tensor mean, stdev;      ///< [M]，含贴目的 FP64 均值和 FP32 标准差，单位为目。
};

/// 对已经过棋规或 count_labels 核验的 M 个计分位置计算分布损失和矩。输入在同一设备，
/// logits 为 FP32 [M,2N²+1]，points 和 offset 为 FP64 [M]，均按当前执子方，越界索引报错。
ScoreDistribution score_distribution(const torch::Tensor& logits, const torch::Tensor& points,
                                      const torch::Tensor& offset);

struct RowLoss {
    torch::Tensor loss;  ///< 当前块对整批均值的贡献，模型设备上的标量。全空时未定义。
    torch::Tensor sums;  ///< 脱离图的 CPU float64 [SumRows,L]，损失与诊断的各深度有效和。
};

/// predictions 对应 batch 从 first 开始的 count 行。full_counts 来自同一完整批次。
/// score_logits 同设备 FP32 [count,L,2N²+1]，与 predictions 共享隐表示，按面积差递增。
/// 仅移动这些行的标签，以整批各头计数为分母。空头与计算图断开。行或输出不匹配抛 invalid_argument。
RowLoss loss_for_rows(const ModelOutput& predictions, const torch::Tensor& score_logits,
                      const TrainingBatch& batch, int64_t first,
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
    std::optional<double> score_rmse_points, mean_gap_points, stdev_gap_points, predicted_stdev_points;
    double gradient_norm = 0;        ///< 裁剪前全模型 L2 范数。
    std::optional<int64_t> peak_allocated_bytes, peak_reserved_bytes;  ///< CUDA 整次更新峰值。
    bool clipped = false;
};

/// 合计各块的 RowLoss::sums 后按有效计数生成全批和逐深度均值。各项均为加权前均值，无分差标签时省略诊断。
TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums);

}  // namespace xiaqi
