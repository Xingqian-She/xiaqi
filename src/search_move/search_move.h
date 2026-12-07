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
    int max_depth = 0;   ///< 须指定正深度，首次模型联调传入训练展开步数 K。
    SearchBudgetMode budget_mode = SearchBudgetMode::Fixed;
    int fixed_budget = kSlowSearchBudget;  ///< 固定模式使用的正预算。
    double temperature = 1;  ///< 有限且非负。正温度按 N^(1/τ) 采样，零温度取最大访问数。
};

/// 自对弈每个真实根确定一次预算。混合模式按 80% 快搜、20% 慢搜独立抽取。
/// 仅对有访问的合法边选着，move 中保存原始次数。零温度并列取较小 ActionId。
/// 终局直接返回 nullopt。无效配置抛 std::invalid_argument，其余失败行为同固定预算入口。
/// 调用方独占 env 和 rng。实走成功时才提交本手的随机数状态，失败可用同一种子状态重试。
std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng);

}  // namespace xiaqi
