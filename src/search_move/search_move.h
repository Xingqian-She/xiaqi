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
    /// 同步读取非空的完整动作前缀，返回该深度执子方的预测。按值捕获本手所需的根记忆。
    std::function<SearchPrediction(std::span<const ActionId>)> evaluate_leaf;
};

/// 每个真实根调用一次。输入是本手独立的 CPU float32 [18,9,9] 张量，引用只借给这次调用。
/// 返回的叶回调由本手独占使用，search_and_play 返回或异常退出时释放该回调及其持有的上下文。
using RootEvaluator = std::function<RootEvaluation(const torch::Tensor&)>;

struct SearchMoveResult {
    RecordedMove move;  ///< 实走动作与落子前的全部非零根访问次数，按 ActionId 升序。
    int budget;         ///< 本手实际分配的模拟数，等于 move.visits 的计数之和。
    Player root_player;
    float root_value;   ///< 实走前根模型对 root_player 的胜负预测。
};

/// GTP、评测或确定性调用传入各自的 limits。搜满固定预算，实走最大访问数的合法动作，并列取较小编号。
/// 已终局返回 nullopt。无效限制、空预测器或无效预测抛 std::invalid_argument。
/// 预测器异常原样传出，成功实走前的失败保留棋局。调用方独占 env，回调期间也须保持棋局稳定。
std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits);

inline constexpr int kFastSearchBudget = 100;
inline constexpr int kSlowSearchBudget = 400;
enum class SearchBudgetMode { Fixed, Mixed };

struct SelfPlaySearchOptions {
    int max_depth = 0;   ///< 独立于训练展开 K 的正搜索深度。
    SearchBudgetMode budget_mode = SearchBudgetMode::Fixed;
    int fixed_budget = kSlowSearchBudget;  ///< 固定模式使用的正预算。
    double temperature = 1;  ///< 有限且非负。正温度按 N^(1/τ) 采样，零温度取最大访问数。
    int fast_budget = kFastSearchBudget, slow_budget = kSlowSearchBudget;
    double slow_probability = .2;
    void validate() const;
    /// 可为一手预留的最大模拟数。固定模式取 fixed_budget，混合模式取 slow_budget。
    int maximum_budget() const;
    /// 从预算推导策略标签门槛。固定模式取 1，混合模式取 slow_budget。
    int64_t policy_visit_threshold() const;
};

/// 每个非终局真实根调用一次。先校验再抽预算，调用方持有本手的临时 RNG。
SearchLimits draw_search_limits(const SelfPlaySearchOptions& options, std::mt19937_64& move_rng);

/// 搜满预算后保存非零访问数并实走一手，成功时才推进 env 和 rng。
/// tree 须属于当前 env，未完成的预算或不能实走的结果抛 logic_error。
SearchMoveResult finish_search_move(GoEnv& env, const SearchTree& tree, double temperature, std::mt19937_64& rng);

/// 自对弈每个真实根确定一次预算。混合模式按 80% 快搜、20% 慢搜独立抽取。
/// 仅对有访问的合法边选着，move 中保存原始次数。零温度并列取较小 ActionId。
/// 终局直接返回 nullopt。无效配置抛 std::invalid_argument，其余失败行为同固定预算入口。
/// 调用方独占 env 和 rng。实走成功时才提交本手的随机数状态，失败可用同一种子状态重试。
std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng);

}  // namespace xiaqi
