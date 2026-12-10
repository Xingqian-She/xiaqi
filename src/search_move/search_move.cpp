#include "search_move/search_move.h"

#include "go_observation/root_observation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace xiaqi {
namespace {

const RootVisit& most_visited(std::span<const RootVisit> visits) {
    // 快照按 ActionId 升序，第一个最大项即为并列时选取的动作。
    return *std::ranges::max_element(visits, {}, &RootVisit::count);
}

ActionId sample_action(std::span<const RootVisit> visits, double temperature, std::mt19937_64& rng) {
    const auto& best = most_visited(visits);
    if (temperature == 0 || visits.size() == 1) {
        return best.action;
    }
    // 以最大次数为基准，极低温时仍有权重 1，其余权重在 [0,1] 内。
    std::vector<double> weights;
    weights.reserve(visits.size());
    for (const auto& visit : visits) {
        const double ratio = static_cast<double>(visit.count) / best.count;
        weights.push_back(std::exp(std::log(ratio) / temperature));
    }
    const auto selected = std::discrete_distribution<std::size_t>(weights.begin(), weights.end())(rng);
    return visits[selected].action;
}

SearchMoveResult play_current_root(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits,
                                   double temperature, std::mt19937_64& rng) {
    limits.validate();
    if (!evaluate_root) {
        throw std::invalid_argument("root evaluator is empty");
    }

    const auto legal = env.legal_actions();
    auto root = evaluate_root(root_observation(env));
    if (!root.evaluate_leaf) {
        throw std::invalid_argument("root evaluation requires a leaf evaluator");
    }
    SearchTree tree(legal, root.prediction, limits);
    while (auto request = tree.next_leaf()) {
        tree.complete_leaf(request, root.evaluate_leaf(*request));
    }

    return finish_search_move(env, tree, temperature, rng);
}

}  // namespace

void SelfPlaySearchOptions::validate() const {
    if (budget_mode != SearchBudgetMode::Fixed && budget_mode != SearchBudgetMode::Mixed)
        throw std::invalid_argument("unknown self-play budget mode");
    if (max_depth < 1 || fixed_budget < 1 || fast_budget < 1 || slow_budget <= fast_budget ||
        !(slow_probability >= 0 && slow_probability <= 1) || !std::isfinite(temperature) || temperature < 0)
        throw std::invalid_argument("invalid self-play search options");
}

int SelfPlaySearchOptions::maximum_budget() const {
    return budget_mode == SearchBudgetMode::Mixed ? slow_budget : fixed_budget;
}

int64_t SelfPlaySearchOptions::policy_visit_threshold() const {
    return budget_mode == SearchBudgetMode::Mixed ? slow_budget : 1;
}

SearchLimits draw_search_limits(const SelfPlaySearchOptions& options, std::mt19937_64& rng) {
    options.validate();
    int budget = options.fixed_budget;
    if (options.budget_mode == SearchBudgetMode::Mixed)
        budget = std::bernoulli_distribution(options.slow_probability)(rng) ? options.slow_budget : options.fast_budget;
    return {budget, options.max_depth};
}

SearchMoveResult finish_search_move(GoEnv& env, const SearchTree& tree, double temperature, std::mt19937_64& rng) {
    if (tree.completed_simulations() != tree.budget()) throw std::logic_error("unfinished search");
    if (!std::isfinite(temperature) || temperature < 0) throw std::invalid_argument("invalid temperature");
    SearchMoveResult result{.budget = tree.budget(), .root_player = env.to_play(), .root_value = tree.root_value()};
    for (const auto& edge : tree.root_edges()) {
        if (edge.visits > 0) {
            result.move.visits.push_back({edge.action, edge.visits});
        }
    }
    auto next_rng = rng;
    result.move.action = sample_action(result.move.visits, temperature, next_rng);
    if (!env.play(result.move.action)) {
        throw std::logic_error("selected root action could not be played");
    }
    rng = next_rng;
    return result;
}

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits) {
    if (env.result()) {
        return std::nullopt;
    }
    std::mt19937_64 rng;
    return play_current_root(env, evaluate_root, limits, 0, rng);
}

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng) {
    if (env.result()) {
        return std::nullopt;
    }
    auto move_rng = rng;
    const auto limits = draw_search_limits(options, move_rng);
    auto result = play_current_root(env, evaluate_root, limits, options.temperature, move_rng);
    rng = move_rng;
    return result;
}

}  // namespace xiaqi
