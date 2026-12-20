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

/// 一批输入的逐盘回执。各列表内保持输入顺序，拒绝项可用同一 ID 修正重送。
struct ImportReport {
    std::vector<GameId> accepted;     ///< 本次首次通过校验的 ID，含随后被淘汰的棋局。
    std::vector<GameId> duplicates;   ///< 同尺寸已接收过的 ID。
    std::vector<RejectedGame> rejected;
};

struct AddGamesResult : ImportReport {
    ReplayBufferStatus status;        ///< 处理完整批输入后的留存状态。
};

struct RetainedGame {
    GameId game_id;
    int move_count;  ///< 可抽起点恰为 [0, move_count)，零手棋也有一条记录。
    bool operator==(const RetainedGame&) const = default;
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

/// 一个尺寸的内存经验池。并发读写同一池或同一随机数引擎时由调用方同步。
class ReplayBuffer {
public:
    /// 建立固定为 size 的空池。要求 1 <= min_train_windows <= target_windows，否则抛出 std::invalid_argument。
    ReplayBuffer(BoardSize size, ReplayBufferConfig config);

    /// 输入只在调用期间借用。先核对每盘尺寸，不匹配以 board_size 字段拒绝，不登记 ID。
    /// 按输入顺序逐盘校验，成功后才登记 ID 并保留完整复盘。
    /// 可在同批或后续调用重试被拒绝的 ID。同尺寸已接收的 ID 在池生命周期内一律归为重复。
    /// 若剔除最小 game_id 后仍有 target_windows 个起点，则整盘淘汰。零手棋贡献零个起点。
    AddGamesResult add_games(std::span<const GameRecord> records);

    /// 按 add_games 的规则处理一盘，向借用的 report 追加一条回执，不清空已有结果。
    void add_game(const GameRecord& record, ImportReport& report);

    /// 已成功接收的 ID 即使被整盘淘汰也返回 true，拒绝项不占用 ID。
    bool has_accepted(GameId id) const { return accepted_ids_.contains(id); }

    /// 按 game_id 升序复制留存明细。无需就绪，不触碰采样随机流。
    std::vector<RetainedGame> retained_games() const;

    /// 返回建池时已校验的容量目标和开训门槛的副本。
    ReplayBufferConfig config() const { return config_; }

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

struct ReplayPoolSpec {
    BoardSize board_size;
    ReplayBufferConfig config;
};

/// 同一棋谱库的分尺寸经验池。只允许通过 add_game 写入，读写并发由调用方同步。
class ReplayPools {
public:
    /// 复制配置并建立空池。空列表、重复尺寸或非法容量与门槛抛 std::invalid_argument。
    explicit ReplayPools(std::span<const ReplayPoolSpec> specs);

    /// 逐盘按棋谱尺寸导入，向 report 追加一条回执。输入只在调用期间借用。
    /// 未配置的尺寸或同一已接收 ID 换尺寸时拒绝，不改变任何池。其余沿用单池契约。
    void add_game(const GameRecord& record, ImportReport& report);

    /// 借用指定池以查询状态或抽样。未配置抛 std::invalid_argument。
    /// 引用在本集合存续且未移动或赋值期间有效，后续导入可能改变所见内容。
    const ReplayBuffer& at(BoardSize size) const;

private:
    std::map<int, ReplayBuffer> pools_;
};

}  // namespace xiaqi
