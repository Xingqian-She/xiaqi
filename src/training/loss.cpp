#include "training/loss.h"
#include "go_observation/root_observation.h"
#include <numeric>
#include <cmath>

namespace xiaqi {
namespace {

void check_tensor(const torch::Tensor& tensor, at::IntArrayRef shape, at::ScalarType dtype,
                  torch::Device device, const char* field) {
    if (!tensor.defined() || tensor.sizes() != shape || tensor.scalar_type() != dtype || tensor.device() != device)
        throw std::invalid_argument(std::string("unexpected shape, dtype or device: ") + field);
}

}  // namespace

LabelCounts count_labels(const TrainingBatch& b) {
    if (!b.actions.defined() || b.actions.dim() != 2 || b.actions.size(0) <= 0)
        throw std::invalid_argument("expected a nonempty batch of actions");
    const auto B = b.actions.size(0), K = b.actions.size(1), L = K + 1;
    check_tensor(b.actions, {B,K}, torch::kInt64, torch::kCPU, "actions");
    check_tensor(b.action_lengths, {B}, torch::kInt64, torch::kCPU, "action_lengths");
    check_tensor(b.root_observation, {B,kObservationChannels,kBoardSize,kBoardSize}, torch::kFloat32, torch::kCPU, "observation");
    check_tensor(b.policy_target, {B,L,kActionCount}, torch::kFloat32, torch::kCPU, "policy_target");
    check_tensor(b.value_target, {B,L}, torch::kFloat32, torch::kCPU, "value_target");
    check_tensor(b.score_target, {B,L}, torch::kFloat64, torch::kCPU, "score_target");
    check_tensor(b.score_offset, {B,L}, torch::kFloat64, torch::kCPU, "score_offset");
    if (((b.action_lengths < 0) | (b.action_lengths > K)).any().item<bool>())
        throw std::invalid_argument("action length outside batch");

    LabelCounts counts;
    std::array masks{b.policy_mask, b.value_mask, b.score_mask};
    for (int h = 0; h < int(masks.size()); ++h) {
        check_tensor(masks[h], {B,L}, torch::kBool, torch::kCPU, "label mask");
        auto depths = masks[h].sum(0, false, torch::kInt64).contiguous();
        auto data = depths.const_data_ptr<int64_t>();
        counts.by_depth[h].assign(data, data + L);
        counts.total[h] = std::accumulate(data, data + L, int64_t{0});
    }
    for (auto h : {ScoreCDF,ScoreMean,ScoreStdev}) {
        counts.by_depth[h] = counts.by_depth[ScorePDF];
        counts.total[h] = counts.total[ScorePDF];
    }
    auto k = (b.score_target-b.score_offset).masked_select(b.score_mask);
    if (!(k.isfinite() & (k.abs() <= kBoardPoints+1e-8) & ((k-k.round()).abs() < 1e-8)).all().item<bool>())
        throw std::invalid_argument("score outside area grid");
    return counts;
}

ScoreDistribution score_distribution(const torch::Tensor& logits, const torch::Tensor& points,
                                      const torch::Tensor& offset) {
    auto bin = (points-offset).round().to(torch::kInt64) + kBoardPoints;
    auto logp = logits.log_softmax(-1);
    auto prob = logp.exp();
    auto ids = torch::arange(2*kBoardPoints+1,bin.options());
    auto cdf = (ids >= bin.unsqueeze(-1)).to(torch::kFloat32);
    auto nll = -logp.gather(1,bin.unsqueeze(1)).squeeze(1);
    auto cdf_loss = (prob.cumsum(1)-cdf).square().sum(1)/kBoardSize;
    // 贴目只平移均值。标准差目标不反传到分布，避免分布主动缩窄。
    auto k = (ids-kBoardPoints).to(torch::kFloat32);
    auto mean_k = (prob.detach()*k).sum(1);
    auto sd = (prob.detach()*(k-mean_k.unsqueeze(1)).square()).sum(1).clamp_min(0).sqrt();
    return {nll,cdf_loss,prob.detach(),mean_k+offset,sd};
}

RowLoss loss_for_rows(const ModelOutput& p, const torch::Tensor& score_logits,
                      const TrainingBatch& b, int64_t first, int64_t count,
                      const LabelCounts& counts) {
    if (first < 0 || count <= 0 || first > b.actions.size(0) - count || !p.logits.defined())
        throw std::invalid_argument("invalid loss rows or predictions");
    const auto L = b.actions.size(1) + 1;
    const auto device = p.logits.device();
    check_tensor(p.logits, {count,L,kActionCount}, torch::kFloat32, device, "logits");
    check_tensor(p.v, {count,L}, torch::kFloat32, device, "v");
    check_tensor(p.score_mean, {count,L}, torch::kFloat32, device, "score_mean");
    check_tensor(p.score_stdev, {count,L}, torch::kFloat32, device, "score_stdev");
    check_tensor(score_logits, {count,L,2*kBoardPoints+1}, torch::kFloat32, device, "score_logits");
    RowLoss result;
    auto sums = torch::zeros({SumRows,L}, p.v.options().dtype(torch::kFloat64));
    auto rows = [&](const torch::Tensor& t) { return t.narrow(0, first, count); };
    // 先取有效位置。缺标签的头不进入 autograd，零填充也不参与数值计算。
    auto valid = [&](const torch::Tensor& mask) { return rows(mask).nonzero().to(device); };
    auto add = [&](int h, const torch::Tensor& depth, const torch::Tensor& losses) {
        sums[h].index_add_(0, depth, losses.detach().to(torch::kFloat64));
        if (h >= HeadCount) return;
        if (counts.total[h] <= 0) throw std::invalid_argument("inconsistent full label counts");
        auto term = losses.sum() * (kLossWeights[h] / counts.total[h]);
        result.loss = result.loss.defined() ? result.loss + term : term;
    };
    if (auto indices = valid(b.policy_mask); indices.size(0)) {
        auto row = indices.select(1,0), depth = indices.select(1,1);
        auto target = rows(b.policy_target).to(device).index({row,depth});
        add(Policy,depth,-(target * p.logits.index({row,depth}).log_softmax(-1)).sum(-1));
    }
    if (auto indices = valid(b.value_mask); indices.size(0)) {
        auto row = indices.select(1,0), depth = indices.select(1,1);
        add(Value,depth,(p.v.index({row,depth}) - rows(b.value_target).to(device).index({row,depth})).square());
    }
    if (auto indices = valid(b.score_mask); indices.size(0)) {
        auto row = indices.select(1,0), depth = indices.select(1,1);
        auto points = rows(b.score_target).to(device).index({row,depth});
        auto offset = rows(b.score_offset).to(device).index({row,depth});
        auto dist = score_distribution(score_logits.index({row,depth}),points,offset);
        add(ScorePDF,depth,dist.nll);
        add(ScoreCDF,depth,dist.cdf_loss);
        auto mean = p.score_mean.index({row,depth});
        auto stdev = p.score_stdev.index({row,depth});
        constexpr float scale = 2.f*kBoardSize;
        add(ScoreMean,depth,((mean-points.to(torch::kFloat32))/scale).square());
        add(ScoreStdev,depth,at::huber_loss(stdev/scale,dist.stdev/scale,at::Reduction::None,1.));
        auto error = mean.detach()-points;
        add(AbsoluteError,depth,error.abs());
        add(SquaredError,depth,error.square());
        add(MeanGap,depth,(mean.detach()-dist.mean).abs());
        add(StdevGap,depth,(stdev.detach()-dist.stdev).abs());
        add(PredictedStdev,depth,stdev);
    }
    result.sums = sums.cpu();
    return result;
}

TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums) {
    const auto L = static_cast<int64_t>(counts.by_depth[Policy].size());
    check_tensor(sums, {SumRows,L}, torch::kFloat64, torch::kCPU, "loss sums");
    auto data = sums.accessor<double, 2>();
    TrainMetrics metrics;
    for (int h = 0; h < HeadCount; ++h) {
        auto& head = metrics.heads[h];
        double sum = 0;
        for (int64_t i = 0; i < L; ++i) {
            auto n = counts.by_depth[h].at(i);
            head.by_depth.push_back({n, n ? data[h][i] / n : 0});
            sum += data[h][i];
        }
        auto total = counts.total[h];
        head.full = {total, total ? sum / total : 0};
        metrics.total_loss += head.full.mean * kLossWeights[h];
    }
    if (auto n = counts.total[ScoreMean]) {
        auto average = [&](Diagnostic d) { return sums[d].sum().item<double>() / n; };
        metrics.score_mae_points = average(AbsoluteError);
        metrics.score_rmse_points = std::sqrt(average(SquaredError));
        metrics.mean_gap_points = average(MeanGap);
        metrics.stdev_gap_points = average(StdevGap);
        metrics.predicted_stdev_points = average(PredictedStdev);
    }
    return metrics;
}

}  // namespace xiaqi
