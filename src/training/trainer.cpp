#include "training/trainer.h"
#include <torch/cuda.h>

namespace xiaqi {
namespace {

void check_chunk(int64_t B, int64_t m) {
    if (B <= 0 || m <= 0 || B % m != 0) throw std::invalid_argument("mini_batch_size must divide positive B");
}

}  // namespace

void StepOptions::validate() const {
    check_chunk(batch_size, mini_batch_size);
    if (unroll < 0 || min_policy_visits < 1)
        throw std::invalid_argument("invalid unroll or min_policy_visits");
}

CheckpointSaveError::CheckpointSaveError(const std::string& reason, std::optional<CheckpointInfo> previous)
    : std::runtime_error(reason), last_checkpoint(std::move(previous)) {}

Trainer::Trainer(ModelConfig config, torch::Device device, AdamWSettings options,
                 uint64_t seed, ModelOrigin origin)
    : model_(std::make_shared<PolicyValueModel>(config)), options_(options), sampler_(seed), origin_(std::move(origin)) {
    options.validate();
    model_->to(device);
}

void Trainer::require_usable_model() const {
    if (failed_update_) throw std::logic_error("failed optimizer update requires checkpoint recovery");
}

PolicyValueModel& Trainer::model() {
    require_usable_model();
    return *model_;
}

const PolicyValueModel& Trainer::model() const {
    require_usable_model();
    return *model_;
}

OptimizerLocation Trainer::optimizer_location() const {
    if (failed_update_) return OptimizerLocation::FailedUpdate;
    if (weights_only_) return OptimizerLocation::WeightsOnly;
    if (active_) return OptimizerLocation::Device;
    if (disk_) return OptimizerLocation::Disk;
    if (staged_ && !staged_->moments.empty()) return OptimizerLocation::Cpu;
    return OptimizerLocation::Fresh;
}

void Trainer::require_training() const {
    if (weights_only_) throw std::logic_error("training_state_required");
    require_usable_model();
}

TrainMetrics backward_batch(PolicyValueModel& model, const TrainingBatch& batch, int64_t mini_batch_size) {
    model.zero_grad(true);
    try {
        auto counts = count_labels(batch);
        const auto B = batch.actions.size(0);
        check_chunk(B, mini_batch_size);
        if (counts.total == std::array<int64_t, HeadCount>{}) throw std::invalid_argument("batch has no supervision");
        auto sums = torch::zeros({HeadCount, batch.actions.size(1) + 1}, torch::kFloat64);
        model.train();
        for (int64_t first = 0; first < B; first += mini_batch_size) {
            auto rows = [&](const torch::Tensor& t) { return t.narrow(0, first, mini_batch_size).to(model.device()); };
            auto predictions = model.forward(rows(batch.root_observation), rows(batch.actions), rows(batch.action_lengths));
            auto block = loss_for_rows(predictions, batch, first, mini_batch_size, counts);
            if (block.loss.defined()) block.loss.backward();
            sums += block.sums;
        }
        return summarize_losses(counts, sums);
    } catch (...) {
        model.zero_grad(true);
        throw;
    }
}

TrainMetrics Trainer::sample_and_train(const ReplayBuffer& pool, StepOptions o, TrainingProgress progress) {
    require_training();
    o.validate();
    auto rng = sampler_;
    auto batch = pool.sample_batch(o.batch_size, o.unroll, rng, {.augment_symmetries = true,
                                                                 .min_policy_visits = o.min_policy_visits});
    auto metrics = train_step(batch, o.mini_batch_size);
    sampler_ = rng;
    origin_.progress = progress;
    return metrics;
}

void Trainer::ensure_optimizer() {
    if (active_) return;
    if (!staged_) staged_ = disk_ ? read_optimizer(*disk_, *model_) : initial_adamw(*model_, options_);
    active_schedules_.clear();
    for (const auto& group : staged_->groups) active_schedules_.push_back(group.options);
    active_ = restore_adamw(*model_, *staged_, step_);
    staged_.reset();
    disk_.reset();
}

TrainMetrics Trainer::train_step(const TrainingBatch& batch, int64_t mini_batch_size) {
    require_training();
    auto version = snapshot_token();
    auto metrics = backward_batch(*model_, batch, mini_batch_size);
    try {
        if (!std::isfinite(metrics.total_loss)) throw std::runtime_error("non-finite training loss");
        metrics.gradient_norm = clip_global_norm(model_->parameters());
        metrics.clipped = metrics.gradient_norm > kMaxGradientNorm;
        ensure_optimizer();
        for (size_t i = 0; i < active_schedules_.size(); ++i)
            active_->param_groups()[i].options().set_lr(active_schedules_[i].learning_rate(step_ + 1));
        metrics.learning_rate = active_->param_groups().front().options().get_lr();
    } catch (...) {
        model_->zero_grad(true);
        throw;
    }
    try {
        active_->step();
        validate_update(*active_);
        // CUDA 的参数改写在对外提交步数前完成。
        if (model_->device().is_cuda()) torch::cuda::synchronize(model_->device().index());
    } catch (...) {
        failed_update_ = true;
        throw;
    }
    origin_.version = std::move(version);
    origin_.progress = {};
    metrics.model_step = ++step_;
    return metrics;
}

void Trainer::stage_optimizer_cpu() {
    if (!active_) return;
    require_training();
    staged_ = snapshot_adamw(*model_, *active_, active_schedules_);
    active_.reset();
    model_->zero_grad(true);
}

AdamWSnapshot Trainer::optimizer_snapshot() const {
    require_training();
    if (active_) return snapshot_adamw(*model_, *active_, active_schedules_);
    if (disk_) return read_optimizer(*disk_, *model_);
    if (!staged_) return initial_adamw(*model_, options_);
    auto copy = *staged_;
    for (auto& [name, m] : copy.moments) {
        m.first = m.first.clone();
        m.second = m.second.clone();
        if (m.max_second.defined()) m.max_second = m.max_second.clone();
    }
    return copy;
}

CheckpointInfo Trainer::save_checkpoint(const std::filesystem::path& path) {
    require_training();
    try {
        if (disk_ && disk_->path == std::filesystem::absolute(path)) {
            verify_checkpoint(*disk_, model_->config());
            return *disk_;
        }
        if (staged_) last_ = write_checkpoint(path, *model_, step_, *staged_, origin_, sampler_);
        else last_ = write_checkpoint(path, *model_, step_, optimizer_snapshot(), origin_, sampler_);
        if (disk_) disk_ = last_;
        return *last_;
    } catch (const std::exception& e) {
        throw CheckpointSaveError(e.what(), last_);
    }
}

std::optional<CheckpointInfo> Trainer::unload_optimizer_to_disk(const std::filesystem::path& path) {
    if (!step_ || weights_only_) return {};
    auto saved = save_checkpoint(path);
    disk_ = saved;
    active_.reset();
    staged_.reset();
    model_->zero_grad(true);
    return saved;
}

CheckpointInfo Trainer::load_checkpoint(const std::filesystem::path& path, LoadMode mode,
                                        const std::string& expected_snapshot) {
    auto loaded = read_checkpoint(path, model_->config(), model_->device(), mode);
    auto next = loaded.info.origin;
    if (next.experiment != origin_.experiment || next.config != origin_.config ||
        (!expected_snapshot.empty() && expected_snapshot != loaded.info.snapshot_id))
        throw std::runtime_error("experiment, config or snapshot mismatch");
    if (loaded.optimizer && origin_.experiment != "-") {
        auto expected = initial_adamw(*loaded.model,options_);
        for (auto& group : expected.groups)
            if (loaded.info.model_step) group.actual_lr = group.options.learning_rate(loaded.info.model_step);
        if (expected.groups != loaded.optimizer->groups) throw std::runtime_error("AdamW config mismatch");
    }
    origin_ = std::move(next);
    sampler_ = loaded.sampler;
    last_ = mode == LoadMode::Resume ? std::optional(loaded.info) : std::nullopt;
    active_.reset();
    disk_.reset();
    model_ = std::move(loaded.model);
    staged_ = std::move(loaded.optimizer);
    step_ = loaded.info.model_step;
    weights_only_ = mode == LoadMode::Weights;
    failed_update_ = false;
    return loaded.info;
}

}  // namespace xiaqi
