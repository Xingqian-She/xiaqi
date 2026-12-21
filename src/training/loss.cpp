#include "training/loss.h"
#include "go_observation/root_observation.h"
#include <cmath>

namespace xiaqi {
namespace {

void check_tensor(const torch::Tensor& tensor, at::IntArrayRef shape, at::ScalarType dtype,
                  torch::Device device, const char* field) {
    if (!tensor.defined() || tensor.sizes() != shape || tensor.scalar_type() != dtype || tensor.device() != device)
        throw std::invalid_argument(std::string("unexpected shape, dtype or device: ") + field);
}

}  // namespace

void LabelCounts::add(const LabelCounts& batch) {
    for (int h = 0; h < HeadCount; ++h) {
        total[h] += batch.total[h];
        auto& depths = by_depth[h];
        const auto& extra = batch.by_depth[h];
        if (depths.size() < extra.size()) depths.resize(extra.size());
        for (size_t i = 0; i < extra.size(); ++i) depths[i] += extra[i];
    }
}

LabelCounts count_labels(const TrainingBatch& b) {
    if (!b.actions.defined() || b.actions.dim() != 2 || b.actions.size(0) <= 0)
        throw std::invalid_argument("expected a nonempty batch of actions");
    const auto B = b.actions.size(0), K = b.actions.size(1), L = K + 1;
    check_tensor(b.actions, {B,K}, torch::kInt64, torch::kCPU, "actions");
    check_tensor(b.action_lengths, {B}, torch::kInt64, torch::kCPU, "action_lengths");
    const auto n = b.board_size.side();
    check_tensor(b.root_observation, {B,kObservationChannels,n,n}, torch::kFloat32, torch::kCPU, "observation");
    check_tensor(b.policy_target, {B,L,b.board_size.action_count()}, torch::kFloat32, torch::kCPU, "policy_target");
    check_tensor(b.value_target, {B,L}, torch::kFloat32, torch::kCPU, "value_target");
    check_tensor(b.policy_mask, {B,L}, torch::kBool, torch::kCPU, "policy_mask");
    check_tensor(b.value_mask, {B,L}, torch::kBool, torch::kCPU, "value_mask");
    const auto lengths = b.action_lengths.accessor<int64_t,1>();
    const auto policy = b.policy_target.accessor<float,3>();
    const auto value = b.value_target.accessor<float,2>();
    const auto has_policy = b.policy_mask.accessor<bool,2>();
    const auto has_value = b.value_mask.accessor<bool,2>();
    LabelCounts counts;
    for (auto& depths : counts.by_depth) depths.resize(L);
    // 在组批边界一次核对并统计。只读有效标签，不为策略分布分配整批临时张量。
    for (int64_t i = 0; i < B; ++i) {
        if (lengths[i] < 0 || lengths[i] > K) throw std::invalid_argument("action length outside batch");
        for (int64_t d = 0; d < L; ++d) {
            if (!has_policy[i][d] && !has_value[i][d]) continue;
            auto invalid = [&](const char* detail) {
                return std::invalid_argument(std::string(detail) + " at row " + std::to_string(i)
                                             + " depth " + std::to_string(d));
            };
            if (d > lengths[i]) throw invalid("label in right padding");
            if (has_policy[i][d]) {
                double sum = 0;
                for (int a = 0; a < b.board_size.action_count(); ++a) {
                    const float p = policy[i][d][a];
                    if (!std::isfinite(p) || p < 0) throw invalid("invalid policy_target");
                    sum += p;
                }
                if (std::abs(sum - 1) > 1e-6) throw invalid("policy_target must sum to one");
                ++counts.total[Policy];
                ++counts.by_depth[Policy][d];
            }
            if (has_value[i][d]) {
                const float v = value[i][d];
                if (v != -1 && v != 0 && v != 1) throw invalid("invalid value_target");
                ++counts.total[Value];
                ++counts.by_depth[Value][d];
            }
        }
    }
    return counts;
}

RowLoss loss_for_rows(const ModelOutput& p, const TrainingBatch& b,
                      int64_t first, int64_t count, const LabelCounts& counts) {
    if (first < 0 || count <= 0 || first > b.actions.size(0) - count || !p.logits.defined())
        throw std::invalid_argument("invalid loss rows or predictions");
    const auto L = b.actions.size(1) + 1;
    const auto device = p.logits.device();
    check_tensor(p.logits, {count,L,b.board_size.action_count()}, torch::kFloat32, device, "logits");
    check_tensor(p.v, {count,L}, torch::kFloat32, device, "v");
    RowLoss result;
    auto sums = torch::zeros({HeadCount,L}, p.v.options().dtype(torch::kFloat64));
    auto rows = [&](const torch::Tensor& t) { return t.narrow(0, first, count); };
    // 先取有效位置。缺标签的头不进入 autograd，零填充也不参与数值计算。
    auto valid = [&](const torch::Tensor& mask) { return rows(mask).nonzero().to(device); };
    auto add = [&](int h, const torch::Tensor& depth, const torch::Tensor& losses) {
        sums[h].index_add_(0, depth, losses.detach().to(torch::kFloat64));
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
    result.sums = sums.cpu();
    return result;
}

TrainMetrics summarize_losses(const LabelCounts& counts, const torch::Tensor& sums) {
    const auto L = static_cast<int64_t>(counts.by_depth[Policy].size());
    check_tensor(sums, {HeadCount,L}, torch::kFloat64, torch::kCPU, "loss sums");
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
    return metrics;
}

}  // namespace xiaqi
