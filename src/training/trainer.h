#pragma once

#include "training/adamw_state.h"
#include "training/loss.h"

namespace xiaqi {

struct StepOptions {
    int64_t batch_size = 4096;
    int unroll = 5;
    int64_t mini_batch_size = 32;
    int64_t min_policy_visits = 1;  ///< 固定预算用 1，混合预算由调用方传入慢搜预算。

    /// 要求正批量、正分块且整除，展开深度非负，策略门槛为正。无效时抛 invalid_argument。
    void validate() const;
};

enum class OptimizerLocation { Fresh, Device, Cpu, Disk, WeightsOnly, FailedUpdate };

class CheckpointSaveError : public std::runtime_error {
public:
    CheckpointSaveError(const std::string& reason, std::optional<CheckpointInfo> previous);
    std::optional<CheckpointInfo> last_checkpoint;
};

/// 对已有 CPU 批次执行完整反向。清除旧梯度，返回全批损失和计数，保留裁剪前参数梯度。
/// mini_batch_size 须为正且整除 B。整批两头均无标签时抛 invalid_argument。
/// 校验或反向异常时清空本次梯度，参数尚未更新。
TrainMetrics backward_batch(PolicyValueModel& model, const TrainingBatch& batch, int64_t mini_batch_size);

/// 持有一个在线模型与对应训练状态。所有调用串行，在完整更新或推理批次之间切换资源。
class Trainer {
public:
    /// seed 仅初始化训练采样器。新模型参数由调用方预先设置的 LibTorch 随机流生成。
    explicit Trainer(ModelConfig config = {}, torch::Device device = torch::kCPU, AdamWSettings options = {},
                     uint64_t seed = std::mt19937_64::default_seed, ModelOrigin origin = {});
    /// 借用当前模型用于推理/检查，成功 load 后重新借用。参数与设备的变更由训练器负责。
    PolicyValueModel& model();
    const PolicyValueModel& model() const;
    int64_t model_step() const { return step_; }
    OptimizerLocation optimizer_location() const;
    const std::optional<CheckpointInfo>& last_checkpoint() const { return last_; }

    /// 只读借用，至下一次更新或加载前有效。推理态无可用的训练采样状态。
    const ModelOrigin& origin() const { return origin_; }
    const std::mt19937_64& sampler() const { require_training(); return sampler_; }

    /// 整批无放回采一次，显式开启八对称。仅训练成功后提交采样状态和本步所属进度。
    /// 池门槛、参数错误沿用 sample_batch 契约。无效分块在抽样前抛 invalid_argument。
    TrainMetrics sample_and_train(const ReplayBuffer& pool, StepOptions options = {}, TrainingProgress progress = {});
    /// 输入为已有 CPU TrainingBatch。成功时一次全局裁剪、一次 AdamW、步数加一，返回一条指标。
    /// 仅推理状态抛 logic_error("training_state_required")。更新前的异常清除临时梯度。
    /// 设备在 AdamW 改写参数期间报错时，须加载完整恢复点后继续。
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
    void require_usable_model() const;
    void require_training() const;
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
