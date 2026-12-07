#include "search_move/search_move.h"

#include "go_observation/root_observation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace xiaqi {
namespace {

int choose_budget(const SelfPlaySearchOptions& options, std::mt19937_64& rng) {
    switch (options.budget_mode) {
    case SearchBudgetMode::Fixed:
        return options.fixed_budget;
    case SearchBudgetMode::Mixed:
        return std::bernoulli_distribution(0.2)(rng) ? kSlowSearchBudget : kFastSearchBudget;
    }
    throw std::invalid_argument("unknown self-play budget mode");
}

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

template<class SelectAction>
SearchMoveResult play_current_root(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits,
                                   SelectAction select_action) {
    limits.validate();
    if (!evaluate_root) {
        throw std::invalid_argument("root evaluator is empty");
    }

    const auto player = env.to_play();
    const auto legal = env.legal_actions();
    auto root = evaluate_root(root_observation(env));
    if (!root.evaluate_leaf) {
        throw std::invalid_argument("root evaluation requires a leaf evaluator");
    }
    SearchTree tree(legal, root.prediction, limits);
    while (auto request = tree.next_leaf()) {
        tree.complete_leaf(request, root.evaluate_leaf(*request));
    }

    SearchMoveResult result{.budget = limits.budget, .root_player = player, .root_value = tree.root_value()};
    for (const auto& edge : tree.root_edges()) {
        if (edge.visits > 0) {
            result.move.visits.push_back({edge.action, edge.visits});
        }
    }
    result.move.action = select_action(result.move.visits);
    if (!env.play(result.move.action)) {
        throw std::logic_error("selected root action could not be played");
    }
    return result;
}

}  // namespace

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits) {
    if (env.result()) {
        return std::nullopt;
    }
    return play_current_root(env, evaluate_root, limits, [](std::span<const RootVisit> visits) {
        return most_visited(visits).action;
    });
}

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng) {
    if (env.result()) {
        return std::nullopt;
    }
    if (!std::isfinite(options.temperature) || options.temperature < 0) {
        throw std::invalid_argument("self-play temperature must be finite and nonnegative");
    }
    auto move_rng = rng;
    const SearchLimits limits{.budget = choose_budget(options, move_rng), .max_depth = options.max_depth};
    auto result = play_current_root(env, evaluate_root, limits, [&](std::span<const RootVisit> visits) {
        return sample_action(visits, options.temperature, move_rng);
    });
    rng = move_rng;
    return result;
}

}  // namespace xiaqi
