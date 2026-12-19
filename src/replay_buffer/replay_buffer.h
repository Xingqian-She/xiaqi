#pragma once

#include "training_window/training_window.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace xiaqi {

struct ReplayBufferConfig {
    std::int64_t target_windows;     ///< 以落子前起点数为单位，整盘保留可超过目标。
    std::int64_t min_train_windows;  ///< 开训门槛，须在 [1, target_windows] 内。
};

struct ReplayBufferStatus {
    std::size_t game_count;
    std::int64_t window_count;
    bool ready;
};

struct RejectedGame {
    GameId game_id;
    std::string field;
    std::optional<std::size_t> line;  ///< 正文错误的行号从 1 开始。
    std::string reason;
};

struct AddGamesResult {
    std::vector<GameId> accepted;     ///< 本次首次通过校验的 ID，含随后被淘汰的棋局。
    std::vector<GameId> duplicates;   ///< 本池已接收过的 ID。
    std::vector<RejectedGame> rejected;
    ReplayBufferStatus status;        ///< 处理完整批输入后的留存状态。
};

struct WindowStart {
    GameId game_id;
    int t;  ///< 根局面的实走下标，0 是空盘黑先。
    bool operator==(const WindowStart&) const = default;
};

struct BatchSamplingOptions {
    bool augment_symmetries = false;     ///< 为批内每行独立等概率选择八种变换之一，默认使用原坐标。
    std::int64_t min_policy_visits = 1;  ///< 传给每行训练窗口的策略访问门槛，须为正数。
};

/// 张量均为连续 CPU 数据，属于返回的批次。第 b 行对应 starts[b]。
struct TrainingBatch {
    BoardSize board_size;            ///< 整批沿用来源池的尺寸，以下 N 为本批边长。
    std::vector<WindowStart> starts;
    torch::Tensor root_observation;  ///< float32 [B,18,N,N]
    torch::Tensor actions;           ///< int64 [B,K]
    torch::Tensor action_lengths;    ///< int64 [B]
    torch::Tensor policy_target;     ///< float32 [B,K+1,N²+1]
    torch::Tensor value_target;      ///< float32 [B,K+1]，各位置执子方视角
    torch::Tensor policy_mask;       ///< bool [B,K+1]
    torch::Tensor value_mask;        ///< bool [B,K+1]，含真实终局
    std::vector<BoardSymmetry> symmetries;  ///< 每行的坐标变换，与 starts 一一对应。
};

/// 一个实验的内存经验池。并发读写同一池或同一随机数引擎时由调用方同步。
class ReplayBuffer {
public:
    /// 建立固定为 size 的空池。要求 1 <= min_train_windows <= target_windows，否则抛出 std::invalid_argument。
    ReplayBuffer(BoardSize size, ReplayBufferConfig config);

    /// 输入只在调用期间借用。先核对每盘尺寸，不匹配以 board_size 字段拒绝，不登记 ID。
    /// 按输入顺序逐盘校验，成功后才登记 ID 并保留完整复盘。
    /// 可在同批或后续调用重试被拒绝的 ID。同尺寸已接收的 ID 在池生命周期内一律归为重复。
    /// 若剔除最小 game_id 后仍有 target_windows 个起点，则整盘淘汰。零手棋贡献零个起点。
    AddGamesResult add_games(std::span<const GameRecord> records);

    /// 返回留存整盘数、实走手数之和，以及是否达到 min_train_windows。
    ReplayBufferStatus status() const;

    /// 用调用方的 rng 在全部 (game_id,t) 中等概率无放回抽 B 个起点，每行按 K 步展开。
    /// 先抽完起点，再按选项用同一 rng 逐行抽变换。默认使用恒等变换，访问门槛只筛选策略。
    /// 返回批次与池寿命独立。池未就绪抛出 std::logic_error。就绪时 B 超出 [1,window_count]、
    /// K 为负或访问门槛非正抛出 std::invalid_argument。上述检查通过后才使用 rng。
    TrainingBatch sample_batch(std::int64_t B, int K, std::mt19937_64& rng, BatchSamplingOptions options = {}) const;

private:
    void retain(GameId id, ReplayedGame game);

    BoardSize size_;
    ReplayBufferConfig config_;
    std::map<GameId, ReplayedGame> games_;
    std::unordered_set<GameId> accepted_ids_;
    std::int64_t window_count_ = 0;
};

}  // namespace xiaqi
