#pragma once

#include "model/model.h"
#include <filesystem>
#include <map>
#include <optional>
#include <random>

namespace xiaqi {

struct AdamWSettings {
    double lr = 2e-4, beta1 = .9, beta2 = .999, eps = 1e-8, weight_decay = .001;
    bool amsgrad = false;
    int64_t warmup_steps = 0;  ///< lr 为目标值。零表示恒定学习率。
    void validate() const;
    /// 第 t 次完整更新的实际学习率；t 从 1 起算。非法步数抛 invalid_argument。
    double learning_rate(int64_t t) const;
    bool operator==(const AdamWSettings&) const = default;
};

struct AdamWGroup {
    AdamWSettings options;
    std::vector<std::string> names;
    double actual_lr = options.lr;  ///< 最近更新使用的组学习率，第零步为配置值。
    bool operator==(const AdamWGroup&) const = default;
};

struct AdamWMoments {
    int64_t step;
    torch::Tensor first, second, max_second;  ///< 独立 CPU FP32 张量，与所属参数同形。AMSGrad 才有 max_second。
};

struct AdamWSnapshot {
    std::vector<AdamWGroup> groups;
    std::map<std::string, AdamWMoments> moments;  ///< 仅包含已经获得梯度并更新过的参数。
};

/// 验证组选项、所有注册参数恰属一组、每参步数与矩的形状和类型。错误抛 invalid_argument。
void validate_snapshot(const AdamWSnapshot& snapshot, const PolicyValueModel& model, int64_t model_step);

enum class LoadMode { Weights, Resume };
/// 仅在成功更新时提交。game_id 是调度器在本步更新前可见的全库棋谱水位，包含未抽取的尺寸。
/// plan_steps 是本实验已完成的计划内更新数，范围 [0, model_step]，额外纯训练不增加它。
/// 具体的循环、阶段由固定计划推导，完局进度以同版棋谱库为准。
struct TrainingProgress {
    int64_t game_id = 0, plan_steps = 0;
    bool operator==(const TrainingProgress&) const = default;
};

/// 每次调用返回独立的十六进制身份，不推进模型、训练或采棋随机流。
std::string snapshot_token();

/// 实验 ID 与配置摘要分别绑定库和有效配置。裸 Trainer 可用默认独立身份。
struct ModelOrigin {
    std::string experiment = "-", config = "-", version = snapshot_token();
    TrainingProgress progress;
    bool operator==(const ModelOrigin&) const = default;
};

struct CheckpointInfo {
    std::filesystem::path path;
    int64_t model_step;
    std::string snapshot_id;  ///< 每次原子提交的独立标识。
    ModelOrigin origin;
    bool weights_only = false;
    bool operator==(const CheckpointInfo&) const = default;
};
struct LoadedCheckpoint {
    CheckpointInfo info;
    std::shared_ptr<PolicyValueModel> model;
    std::optional<AdamWSnapshot> optimizer;
    std::mt19937_64 sampler;  ///< 仅 Resume 模式有效。
};

/// 串行借用同一步的模型及具名 CPU 状态。写同目录临时文件，关闭后原子替换。
/// 失败抛异常，原目标可读，调用方继续持有传入状态。第 0 步允许空历史。
CheckpointInfo write_checkpoint(const std::filesystem::path& path, const PolicyValueModel& model,
                                int64_t model_step, const AdamWSnapshot& optimizer,
                                const ModelOrigin& origin = {}, const std::mt19937_64& sampler = std::mt19937_64{});

/// 仅导出 FP32 权重和来源，不可续训。验证后通过同目录硬链接原子发布，目标已存在或无法建链时抛异常。
CheckpointInfo write_weights(const std::filesystem::path& path, const PolicyValueModel& model,
                             int64_t step, const ModelOrigin& origin);

/// 先校验格式、配置和独立数据段，再产生指定设备的新模型。Weights 只读模型段。
/// Resume 还检查完整优化器历史。文件、配置或完整性错误抛异常，调用方原对象仍有效。
LoadedCheckpoint read_checkpoint(const std::filesystem::path& path, const ModelConfig& expected,
                                 torch::Device device, LoadMode mode = LoadMode::Resume);

/// 已卸载的优化器按快照标识和步数取回。流式核对权重，只反序列化训练段。
/// 路径被替换、内容损坏或模型配置不匹配时抛异常。
AdamWSnapshot read_optimizer(const CheckpointInfo& expected, const PolicyValueModel& model);

/// 复用已提交的完整恢复点前，核对身份、配置及两段内容校验和。流式读取，不创建模型或优化器。
void verify_checkpoint(const CheckpointInfo& expected, const ModelConfig& config);

/// 校验已存在的纯权重（头部、模型配置和 CRC），不加载张量。完整档或损坏时抛异常。
CheckpointInfo verify_weights(const std::filesystem::path& path, const ModelConfig& config);

}  // namespace xiaqi
