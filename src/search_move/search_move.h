#pragma once

#include "game_record/game_record.h"
#include "mcts/search_tree.h"

#include <torch/types.h>

#include <functional>
#include <optional>
#include <random>
#include <span>

namespace xiaqi {

struct RootEvaluation {
    SearchPrediction prediction;  ///< 本手落子前的真实根预测。
    /// 同步读取从当前段 ROOT 出发的非空后缀，返回该深度执子方的预测。按值捕获本段根记忆。
    std::function<SearchPrediction(std::span<const ActionId>)> evaluate_leaf;
};

/// 每个真实根或分段起点调用一次。输入是独立的 CPU float32 [18,N,N]，引用只借给这次调用。
/// 返回的叶回调由本手独占使用，search_and_play 返回或异常退出时释放该回调及其持有的上下文。
using RootEvaluator = std::function<RootEvaluation(const torch::Tensor&)>;

struct SearchMoveResult {
    RecordedMove move;  ///< 实走动作与落子前的全部非零根访问次数，按 ActionId 升序。
    int budget;         ///< 本手实际分配的模拟数，等于 move.visits 的计数之和。
    Player root_player;
    float root_value;   ///< 实走前根模型对 root_player 的胜负预测。
};

inline constexpr int kDefaultSegmentLength = 5;

/// GTP、评测或确定性调用传入各自的 limits。搜满固定预算，实走最大访问数的合法动作，并列取较小编号。
/// 预测宽度必须与 env.board_size() 一致。已终局返回 nullopt。
/// 无效限制、空预测器或无效预测抛 std::invalid_argument。
/// 预测器异常原样传出，成功实走前的失败保留棋局。调用方独占 env，回调期间也须保持棋局稳定。
/// segment_length 为正时逐叶复盘并周期性重新编码；不接受 0。
std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits,
                                                int segment_length = kDefaultSegmentLength);

struct RuleLeaf {
    std::optional<int> terminal_value;  ///< 非终局为空，否则是终局下一执子方的胜负，和棋为 0。
    std::vector<ActionId> legal;
    size_t anchor_depth = 0;  ///< 该请求依赖的局部 ROOT 在整树的深度。
    torch::Tensor observation;  ///< 首次建立分段时的独立 CPU FP32 [18,N,N]，其余未定义。
};

/// 分别累计两种棋盘上成功落下的手数，含 pass。整条合法试走可一次登记。
struct PlayCounts {
    uint64_t reference = 0, fast = 0;
    void add(const GoEnv& game, size_t moves) {
        (game.implementation() == BoardImpl::Fast ? fast : reference) += moves;
    }
};

struct RuleTiming {
    double copy_ms = 0, play_ms = 0, legal_ms = 0, observation_ms = 0;
    LegalStats leaf_actions;
    PlayCounts leaf_plays;
};

/// 每盘独占的试走空间。每次完整复制真实根，只复用内存。没有借用根或上次分支的状态。
class LeafReplay {
public:
    /// 在独立副本上重放非空前缀。终局优先，每个非终局段边界返回新观测。
    /// max_depth=0 表示不限深度。timing 非空时累加 CPU 耗时。返回结果独立于后续调用。
    /// 深度或前缀长度无效抛 invalid_argument，树内走法非法抛 logic_error，失败后仍可复用。
    RuleLeaf evaluate(const GoEnv& root, std::span<const ActionId> prefix, int max_depth, int segment_length,
                      RuleTiming* timing = nullptr);
private:
    std::optional<GoEnv> scratch_;
};

inline constexpr int kFastSearchBudget = 100;
inline constexpr int kSlowSearchBudget = 600;
enum class SearchBudgetMode { Fixed, Mixed };

struct SelfPlaySearchOptions {
    int max_depth = 0;   ///< 0 不限整树深度，正数独立于训练展开 K。
    SearchBudgetMode budget_mode = SearchBudgetMode::Fixed;
    int fixed_budget = kSlowSearchBudget;  ///< 固定模式使用的正预算。
    double temperature = 1;  ///< 有限且非负。正温度按 N^(1/τ) 采样，零温度取最大访问数。
    int fast_budget = kFastSearchBudget, slow_budget = kSlowSearchBudget;
    double slow_probability = .25;
    int segment_length = kDefaultSegmentLength;  ///< 正数为重编码周期。
    double noise_fraction = 0, noise_concentration = 10;
    std::optional<double> temperature_end;  ///< [0,temperature]。缺省保持固定温度。
    /// 按本盘尺寸与已实走手数从 temperature 向终值衰减，半衰期为两倍边长。负手数抛 invalid_argument。
    double move_temperature(BoardSize size, int played) const;
    void validate() const;
    /// 可为一手预留的最大模拟数。固定模式取 fixed_budget，混合模式取 slow_budget。
    int maximum_budget() const;
    /// 从预算推导策略标签门槛。固定模式取 1，混合模式取 slow_budget。
    int64_t policy_visit_threshold() const;
};

/// 每个非终局真实根调用一次。先校验再抽预算，调用方持有本手的临时 RNG。
SearchLimits draw_search_limits(const SelfPlaySearchOptions& options, std::mt19937_64& move_rng);

/// 搜满预算后保存非零访问数并实走一手，成功时才推进 env 和 rng。
/// 树与棋局尺寸不符或温度非法抛 invalid_argument。tree 须属于当前 env，未完成的预算或不能实走的结果抛 logic_error。
SearchMoveResult finish_search_move(GoEnv& env, const SearchTree& tree, double temperature, std::mt19937_64& rng);

/// 自对弈每个真实根确定一次预算。混合模式按 slow_probability 独立抽取。
/// 仅对有访问的合法边选着，move 中保存原始次数。零温度并列取较小 ActionId。
/// 终局直接返回 nullopt。无效配置抛 std::invalid_argument，
/// 其余失败行为同固定预算入口。
/// 调用方独占 env 和 rng。实走成功时才提交本手的随机数状态，失败可用同一种子状态重试。
std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng);

}  // namespace xiaqi
