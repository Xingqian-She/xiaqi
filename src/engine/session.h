#pragma once

#include "engine/protocol.h"

namespace xiaqi::engine {

/// 一个实验中的在线模型、采样 RNG 和可释放的池。仅由执行线程在完整更新之间访问。
class Session {
public:
    Session(std::filesystem::path root, const Settings& settings);
    int64_t step() const { return trainer_.model_step(); }
    ReplayBufferStatus pool_status() const;
    /// 只读权重或更新损坏时抛 logic_error；其余状态返回本池是否可抽一个完整 batch。
    bool can_train() const;
    /// 返回一次已提交更新的指标；调用者须已检查 can_train()。
    TrainMetrics update();
    /// 空闲时创建本次采集上下文，自动暂存设备优化器。advance 每次只执行一个推理批。
    /// 可选 review_games 为本次请求的开局序号数组，trial_resign 控制独立试算，参数无效抛异常。
    void begin_selfplay(int games, const Json& request = Json::object());
    void advance_selfplay(const OnFinishedGame& on_game);
    /// 先析构所有棋局和缓存，再返回本次实际工作量与适用的 CUDA 显存统计。
    Json end_selfplay();
    /// 同步执行短命令并返回 result 对象。写盘错误带最近写成的文件，加载失败保留原状态。
    Json command(const std::string& name, const Json& args, const Json& task);
    /// 为失败回执提供与 status.last_checkpoint 同形的数据。加载来源独立于此字段。
    Json last_checkpoint() const;
    /// 仅供同步诊断借用当前模型；重新加载后须重新借用。
    const MuZeroModel& model() const { return trainer_.model(); }
private:
    std::filesystem::path save_path() const;
    Json checkpoint_fields(const CheckpointInfo& info) const;
    Json save(bool quitting);
    Json unload_optimizer(const Json& args);
    std::filesystem::path root_;
    Settings settings_;
    Trainer trainer_;
    std::mt19937_64 rng_;
    std::mt19937_64 selfplay_seeds_;
    uint64_t next_local_id_ = 1;
    std::unique_ptr<SelfPlay> collection_;
    std::optional<ReplayBuffer> pool_;
    std::optional<CheckpointInfo> current_;
    Json last_save_error_ = nullptr;
};

}  // namespace xiaqi::engine
