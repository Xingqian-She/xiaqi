#pragma once

#include "training/adamw_state.h"
#include "training/step.h"
#include <stdexcept>

namespace xiaqi {

enum class OptimizerLocation { Fresh, Device, Cpu, Disk, WeightsOnly, FailedUpdate };

/// 当前只加载了推理权重，未恢复训练所需的采样器和优化器。
class TrainingStateRequired : public std::logic_error {
public:
    TrainingStateRequired() : std::logic_error("training_state_required") {}
};

/// before 是当前合法进度。水位倒退、计划步数倒退或一次前进超过一步时抛 invalid_argument。
/// 供请求预检与实际抽样共用，计划步数由此保持不超过全局更新数。
void validate_progress(TrainingProgress before, TrainingProgress next);

class CheckpointSaveError : public std::runtime_error {
public:
    CheckpointSaveError(const std::string& reason, std::optional<CheckpointInfo> previous);
    std::optional<CheckpointInfo> last_checkpoint;
};

/// 持有一个在线模型与对应训练状态。所有调用串行，在完整更新或推理批次之间切换资源。
class Trainer {
public:
    /// seed 仅初始化训练采样器。新模型参数由调用方预先设置的 LibTorch 随机流生成。
    /// 初始 game_id 非负、plan_steps 必须为零。续训时只传匹配的实验和配置身份，
    /// 再用 load_checkpoint 恢复进度、权重版本及采样历史。非法初始进度抛 invalid_argument。
    explicit Trainer(ModelConfig config = {}, torch::Device device = torch::kCPU, AdamWSettings options = {},
                     uint64_t seed = std::mt19937_64::default_seed, ModelOrigin origin = {});
    /// 借用当前模型用于推理/检查，成功 load 后重新借用。参数与设备的变更由训练器负责。
    PolicyValueModel& model();
    const PolicyValueModel& model() const;
    int64_t model_step() const { return step_; }
    OptimizerLocation optimizer_location() const;
    const std::optional<CheckpointInfo>& last_checkpoint() const { return last_; }
    /// 预检能否训练或保存完整状态。仅推理态抛 TrainingStateRequired，更新损坏抛 logic_error。
    /// 不分配优化器或抽样，允许新建的第零步和暂存至 CPU、磁盘的训练态。
    void require_training() const;

    /// 只读借用，至下一次更新或加载前有效。推理态无可用的训练采样状态。
    const ModelOrigin& origin() const { return origin_; }
    const std::mt19937_64& sampler() const { require_training(); return sampler_; }

    /// 整批无放回采一次，显式开启八对称。仅训练成功后提交采样状态和本步所属进度。
    /// 池门槛、参数错误沿用 sample_batch 契约。省略进度时保留原值，显式值在抽样前按 validate_progress 校验。
    TrainMetrics sample_and_train(const ReplayBuffer& pool, StepOptions options = {},
                                  std::optional<TrainingProgress> progress = std::nullopt);
    /// 同步借用多池和非空计划。按 training_deficits 校验，缺数据抛 logic_error，非法计划抛 invalid_argument。
    /// 各池按序无放回抽样并逐行八对称，整步成功才一起提交采样器、progress 和新版本。失败规则同 train_step。
    TrainMetrics sample_and_train(const ReplayPools& pools, std::span<const PoolBatch> plan,
                                  std::optional<TrainingProgress> progress = std::nullopt);
    /// 输入和借用约束同 backward_batches。保留采样器与进度。成功时一次全局裁剪、一次 AdamW、步数和版本各推进一次。
    /// 仅推理状态抛 TrainingStateRequired。更新前的异常清除临时梯度。
    /// 设备在 AdamW 改写参数期间报错时，须加载完整恢复点后继续。
    TrainMetrics train_step(std::span<const BatchView> batches);
    /// 等价于只传一个 BatchView 的 train_step。同步借用 CPU 批次。
    TrainMetrics train_step(const TrainingBatch& batch, int64_t mini_batch_size);

    /// 成功暂存后释放活优化器和梯度，模型留在原设备。重复调用或无历史时直接成功。
    void stage_optimizer_cpu();
    /// 返回独立、具名的 CPU 状态，用于诊断和核对。磁盘状态会从配套恢复点读取。
    AdamWSnapshot optimizer_snapshot() const;
    /// 原子保存完整训练状态。写失败抛 CheckpointSaveError，携带最近成功路径。
    CheckpointInfo save_checkpoint(const std::filesystem::path& path);
    /// 原子保存成功后释放优化器及主存矩，下次 train_step 自动接回。无历史返回 nullopt。
    std::optional<CheckpointInfo> unload_optimizer_to_disk(const std::filesystem::path& path);
    /// 临时对象通过校验后一起替换模型和训练关联。Weights 只允许推理。失败保留当前进度。
    CheckpointInfo load_checkpoint(const std::filesystem::path& path, LoadMode mode = LoadMode::Resume,
                                   const std::string& expected_snapshot = {});
private:
    struct BatchSource {
        const ReplayBuffer& pool;
        StepOptions options;
    };
    TrainMetrics train_from(std::span<const BatchSource> sources, TrainingProgress progress);
    void require_usable_model() const;
    void ensure_optimizer();
    std::shared_ptr<PolicyValueModel> model_;
    AdamWSettings options_;
    int64_t step_ = 0;
    std::mt19937_64 sampler_;
    ModelOrigin origin_;
    bool weights_only_ = false;
    bool failed_update_ = false;
    std::unique_ptr<torch::optim::AdamW> active_;
    std::vector<AdamWSettings> active_schedules_;
    std::optional<AdamWSnapshot> staged_;
    std::optional<CheckpointInfo> disk_, last_;
};

}  // namespace xiaqi
