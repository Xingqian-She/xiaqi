#pragma once

#include "engine/protocol.h"

namespace xiaqi::engine {

/// 一个实验中的在线模型、采样 RNG 和可整体释放的分尺寸池。仅由执行线程在完整更新之间访问。
class Session {
public:
    Session(std::filesystem::path root, const Settings& settings);
    int64_t step() const { return trainer_.model_step(); }
    /// 当前采棋尺寸对应的训练池状态。首次导入前和卸载后返回空池状态。
    ReplayBufferStatus pool_status() const;
    /// 只读权重或更新损坏时抛 logic_error；其余状态只检查当前训练池是否可抽一个完整 batch。
    bool can_train() const;
    /// 返回一次已提交更新的指标；调用者须已检查 can_train()。
    TrainMetrics update(TrainingProgress progress);
    /// 请求可省略 board_size，提供时必须与实验一致。类型或尺寸错误抛 FieldError，不修改状态。
    void check_board_size(const Json& request) const;
    /// 空闲时创建本次采集上下文，自动暂存设备优化器。advance 一次推进每槽至多一个请求，可含多个物理批。
    /// 先核对请求尺寸，再初始化采棋流。collection_id 为已提交的采集序号，partial_round 表示补采。
    /// 可选 review_games 为本次请求的开局序号数组，trial_resign 控制独立试算。
    /// 自动模式同时提供 resign_threshold（试算档位或 null 关闭）及请求内 resign_allowed。非法参数抛异常。
    void begin_selfplay(int games, const Json& request = Json::object());
    void advance_selfplay(const OnFinishedGame& on_game);
    /// 先析构所有棋局和缓存，再返回实际 board_size、本次工作量与适用的 CUDA 显存统计。
    Json end_selfplay();
    /// 同步执行短命令并返回 result 对象。add_games 按盘入池，status 可用 include_games 查询留存明细。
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
    Json pool_states(bool include_games) const;
    std::filesystem::path save_path() const;
    Json checkpoint_fields(const CheckpointInfo& info) const;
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
