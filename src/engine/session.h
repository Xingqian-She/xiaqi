#pragma once

#include "engine/settings.h"
#include "training/trainer.h"

namespace xiaqi::engine {

/// 一个实验中的在线模型、采样 RNG 和可整体释放的分尺寸池。仅由执行线程在完整更新之间访问。
class Session {
public:
    Session(std::filesystem::path root, const Settings& settings);
    int64_t step() const { return trainer_.model_step(); }
    /// 最近一次完整更新的进度。未指定 progress 的引擎训练请求保留原计划位置。
    TrainingProgress progress() const { return trainer_.origin().progress; }
    /// 默认训练池状态，与当前采棋任务无关。首次导入前和卸载后返回空池状态。
    ReplayBufferStatus pool_status() const;
    /// 解码 train 请求。省略 batches 时使用默认尺寸和配置，显式列表与顶层 board_size 互斥。
    /// 返回独立的有序计划。字段错误抛 invalid_argument，调用方须再用 deficits 检查可执行性。
    std::vector<PoolBatch> training_plan(const Json& request) const;
    /// 只读权重或更新损坏时抛 logic_error。其余按 training_deficits 校验，不分配持久池或消耗随机数。
    std::vector<PoolDeficit> deficits(std::span<const PoolBatch> plan) const;
    /// 同步借用已通过 deficits 检查的计划，返回整步提交后的指标。失败规则同 Trainer::sample_and_train。
    TrainMetrics update(std::span<const PoolBatch> plan, TrainingProgress progress);
    /// 空闲时创建本次采集上下文，自动暂存设备优化器。advance 一次推进每槽至多一个请求，可含多个物理批。
    /// board_size 可选任一已配置池，缺省用默认尺寸。尺寸错误在初始化采棋流前抛 FieldError。
    /// collection_id 为已提交的采集序号，partial_round 表示补采。
    /// 可选 review_games 为本次请求的开局序号数组，trial_resign 控制独立试算。
    /// 自动模式同时提供 resign_threshold（试算档位或 null 关闭）及请求内 resign_allowed。非法参数抛异常。
    /// 成功时返回首次推理之前确定的缓存预算及初始计数副本。
    EncoderCacheStats begin_selfplay(int games, const Json& request = Json::object());
    void advance_selfplay(const OnFinishedGame& on_game);
    /// 释放所有棋局、缓存和排队请求，返回实际尺寸、工作量、物理批量、等待与触发统计及适用的 CUDA 显存统计。
    /// 中止时 batching.pending 为丢弃的未编码行数，完局不受影响。
    Json end_selfplay();
    /// 同步执行短命令并返回 result 对象。search_probe 与采棋共用尺寸及配置选择，eval_move 只接受默认尺寸。
    /// add_games 按盘入池，status 可用 include_games 查询留存明细，顶层尺寸和池始终指默认配置。
    /// unload_replay_buffer 释放所有池及去重记录。写盘错误带最近写成的文件，加载失败保留原状态。
    Json command(const std::string& name, const Json& args, const Json& task);
    /// 为失败回执提供与 status.last_checkpoint 同形的数据。包括最近一次完整加载的来源。
    Json last_checkpoint() const;
    /// 返回当前权重独立身份，加载或更新后重新获取。
    const std::string& version() const { return trainer_.origin().version; }
    /// 当前采集请求内的开局序号，独立于完局顺序。
    uint64_t opening(uint64_t local_id) const { return local_id - collection_first_; }
    /// 仅供同步诊断借用当前模型；重新加载后须重新借用。
    const PolicyValueModel& model() const { return trainer_.model(); }
private:
    void check_default_size(const Json& request) const;
    const SelfPlayOptions& request_selfplay(const Json& request) const;
    Json pool_states(bool include_games) const;
    Json evaluate_move(const Json& args);
    Json probe_roots(const Json& args);
    Json add_games(const Json& args);
    Json load_checkpoint(const Json& args);
    std::filesystem::path save_path() const;
    Json checkpoint_fields(const CheckpointInfo& info) const;
    /// 复用身份和校验均通过的归档。同一步的其他版本占用主名时用版本后缀，冲突或损坏抛异常。
    CheckpointInfo export_weights() const;
    Json save(bool quitting);
    Json unload_optimizer(const Json& args);
    std::filesystem::path root_;
    Settings settings_;
    Trainer trainer_;
    uint64_t collection_first_ = 0;
    std::mt19937_64 selfplay_seeds_;
    uint64_t next_local_id_ = 1;
    std::unique_ptr<SelfPlay> collection_;
    std::optional<ReplayPools> pools_;
    std::optional<CheckpointInfo> current_;
    Json last_save_error_ = nullptr;
};

}  // namespace xiaqi::engine
