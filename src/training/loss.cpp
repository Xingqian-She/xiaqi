#include "training/loss.h"
#include "go_observation/root_observation.h"
#include <numeric>

namespace xiaqi {
namespace {

void check_tensor(const torch::Tensor& tensor, at::IntArrayRef shape, at::ScalarType dtype,
                  torch::Device device, const char* field) {
    if (!tensor.defined() || tensor.sizes() != shape || tensor.scalar_type() != dtype || tensor.device() != device)
        throw std::invalid_argument(std::string("unexpected shape, dtype or device: ") + field);
}

constexpr double score_weight = 0.1;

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
    if (((b.action_lengths < 0) | (b.action_lengths > K)).any().item<bool>())
        throw std::invalid_argument("action length outside batch");

    LabelCounts counts;
    std::array masks{b.policy_mask, b.value_mask, b.score_mask};
    for (int h = 0; h < HeadCount; ++h) {
        check_tensor(masks[h], {B,L}, torch::kBool, torch::kCPU, "label mask");
        auto depths = masks[h].sum(0, false, torch::kInt64).contiguous();
        auto data = depths.const_data_ptr<int64_t>();
        counts.by_depth[h].assign(data, data + L);
        counts.total[h] = std::accumulate(data, data + L, int64_t{0});
    }
    return counts;
}

RowLoss loss_for_rows(const ModelOutput& p, const TrainingBatch& b, int64_t first, int64_t count,
                      const LabelCounts& counts) {
    if (first < 0 || count <= 0 || first > b.actions.size(0) - count || !p.logits.defined())
        throw std::invalid_argument("invalid loss rows or predictions");
    const auto L = b.actions.size(1) + 1;
    const auto device = p.logits.device();
    check_tensor(p.logits, {count,L,kActionCount}, torch::kFloat32, device, "logits");
    check_tensor(p.v, {count,L}, torch::kFloat32, device, "v");
    check_tensor(p.d, {count,L}, torch::kFloat32, device, "d");
    RowLoss result;
    auto sums = torch::zeros({4,L}, p.v.options().dtype(torch::kFloat64));
    auto rows = [&](const torch::Tensor& t) { return t.narrow(0, first, count); };
    // 先取有效位置。缺标签的头不进入 autograd，零填充也不参与数值计算。
    auto contribute = [&](Head head, const torch::Tensor& mask, const auto& compute) {
        auto indices = rows(mask).nonzero();
        if (indices.size(0) == 0) return;
        if (counts.total[head] <= 0) throw std::invalid_argument("inconsistent full label counts");
        indices = indices.to(device);
        auto row = indices.select(1,0), depth = indices.select(1,1);
        auto losses = compute(row, depth);
        sums[head].index_add_(0, depth, losses.detach().to(torch::kFloat64));
        auto term = losses.sum() * ((head == Score ? score_weight : 1.) / counts.total[head]);
        result.loss = result.loss.defined() ? result.loss + term : term;
    };
    contribute(Policy, b.policy_mask, [&](const auto& row, const auto& depth) {
        auto target = rows(b.policy_target).to(device).index({row,depth});
        return -(target * p.logits.index({row,depth}).log_softmax(-1)).sum(-1);
    });
    contribute(Value, b.value_mask, [&](const auto& row, const auto& depth) {
        return (p.v.index({row,depth}) - rows(b.value_target).to(device).index({row,depth})).square();
    });
    contribute(Score, b.score_mask, [&](const auto& row, const auto& depth) {
        auto points = rows(b.score_target).to(device).index({row,depth});
        auto prediction = p.d.index({row,depth});
        auto error = (prediction.detach().to(torch::kFloat64) * 10 - points).abs();
        sums[3].index_add_(0, depth, error);
        return at::huber_loss(prediction, (points / 10).to(prediction.scalar_type()), at::Reduction::None, 1.);
    });
    result.sums = sums.cpu();
    return result;
}

TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums) {
    const auto L = static_cast<int64_t>(counts.by_depth[Policy].size());
    check_tensor(sums, {4,L}, torch::kFloat64, torch::kCPU, "loss sums");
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
        metrics.total_loss += head.full.mean * (h == Score ? score_weight : 1.);
    }
    if (counts.total[Score]) metrics.score_mae_points = sums[3].sum().item<double>() / counts.total[Score];
    return metrics;
}

}  // namespace xiaqi
