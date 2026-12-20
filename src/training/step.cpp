#include "training/step.h"
#include <algorithm>
#include <set>

namespace xiaqi {
namespace {

void check_chunk(int64_t batch_size, int64_t mini_batch_size) {
    if (batch_size <= 0 || mini_batch_size <= 0 || batch_size % mini_batch_size != 0)
        throw std::invalid_argument("mini_batch_size must divide positive batch_size");
}

void check_size(std::set<int>& seen, BoardSize size) {
    if (!seen.insert(size.side()).second)
        throw std::invalid_argument("duplicate training board_size: " + std::to_string(size.side()));
}

// 每次只在模型设备上保留一个分块的图。原始和在 CPU 上按本池深度累计，用于两级指标。
torch::Tensor backward_rows(PolicyValueModel& model, BatchView view, const LabelCounts& full) {
    const auto& [batch, chunk] = view;
    auto sums = torch::zeros({HeadCount, batch.actions.size(1) + 1}, torch::kFloat64);
    for (int64_t first = 0; first < batch.actions.size(0); first += chunk) {
        auto rows = [&](const torch::Tensor& t) { return t.narrow(0, first, chunk).to(model.device()); };
        auto predictions = model.forward(rows(batch.root_observation), rows(batch.actions), rows(batch.action_lengths));
        auto block = loss_for_rows(predictions, batch, first, chunk, full);
        if (!block.sums.isfinite().all().item<bool>()) throw std::runtime_error("non-finite training loss");
        if (block.loss.defined()) block.loss.backward();
        sums += block.sums;
    }
    return sums;
}

}  // namespace

void StepOptions::validate() const {
    check_chunk(batch_size, mini_batch_size);
    if (unroll < 0) throw std::invalid_argument("unroll must be nonnegative");
    if (min_policy_visits < 1) throw std::invalid_argument("min_policy_visits must be positive");
}

std::vector<PoolDeficit> training_deficits(const ReplayPools& pools, std::span<const PoolBatch> plan) {
    if (plan.empty()) throw std::invalid_argument("batches must not be empty");
    std::set<int> seen;
    std::vector<PoolDeficit> deficits;
    for (const auto& [size, options] : plan) {
        check_size(seen, size);
        options.validate();
        const auto& pool = pools.at(size);
        const auto config = pool.config();
        if (options.batch_size > config.target_windows)
            throw std::invalid_argument("batch_size exceeds target_windows for board_size " + std::to_string(size.side()));
        const auto required = std::max(config.min_train_windows, options.batch_size);
        const auto available = pool.status().window_count;
        if (available < required) deficits.push_back({size, available, required});
    }
    return deficits;
}

TrainMetrics backward_batches(PolicyValueModel& model, std::span<const BatchView> batches) {
    model.zero_grad(true);
    try {
        if (batches.empty()) throw std::invalid_argument("batches must not be empty");
        std::set<int> seen;
        LabelCounts full;
        std::vector<LabelCounts> counts;
        for (const auto& [batch, chunk] : batches) {
            check_size(seen, batch.board_size);
            counts.push_back(count_labels(batch));
            check_chunk(batch.actions.size(0), chunk);
            full.add(counts.back());
        }
        if (full.total == std::array<int64_t, HeadCount>{}) throw std::invalid_argument("step has no supervision");

        model.train();
        auto sums = torch::zeros({HeadCount, static_cast<int64_t>(full.by_depth[Policy].size())}, torch::kFloat64);
        std::vector<BatchMetrics> details;
        for (size_t i = 0; i < batches.size(); ++i) {
            const auto& [batch, chunk] = batches[i];
            auto local = backward_rows(model, batches[i], full);
            sums.narrow(1, 0, local.size(1)).add_(local);
            auto metrics = summarize_losses(counts[i], local);
            details.push_back({batch.board_size, batch.actions.size(0), chunk, metrics.total_loss, std::move(metrics.heads)});
        }
        auto metrics = summarize_losses(full, sums);
        metrics.batches = std::move(details);
        return metrics;
    } catch (...) {
        model.zero_grad(true);
        throw;
    }
}

TrainMetrics backward_batch(PolicyValueModel& model, const TrainingBatch& batch, int64_t mini_batch_size) {
    return backward_batches(model, std::array{BatchView{batch, mini_batch_size}});
}

}  // namespace xiaqi
