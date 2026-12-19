#include "search_move/search_move.h"

#include "go_observation/root_observation.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>
#include <vector>
#include <map>

namespace xiaqi {
namespace {

void check_search_board(const GoEnv& env) {
    if (env.board_size() != kSearchBoard) {
        throw std::invalid_argument("search requires a 9x9 board");
    }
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

SearchMoveResult play_current_root(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits,
                                   const SelfPlaySearchOptions& options, std::mt19937_64& rng) {
    limits.validate();
    if (!evaluate_root) throw std::invalid_argument("root evaluator is empty");
    if (options.segment_length <= 0)
        throw std::invalid_argument("search requires a positive segment length");

    const auto legal = env.legal_actions();
    auto root = evaluate_root(root_observation(env));
    if (!root.evaluate_leaf) {
        throw std::invalid_argument("root evaluation requires a leaf evaluator");
    }
    SearchTree tree(legal, root.prediction, limits);
    if (options.noise_fraction > 0) {
        std::mt19937_64 noise_rng(rng());
        tree.mix_root_noise(options.noise_fraction, options.noise_concentration, noise_rng);
    }
    std::map<int64_t,RootEvaluation> anchors;
    anchors.emplace(0, std::move(root));
    while (auto request = tree.next_leaf()) {
        auto leaf = replay_search_leaf(env, *request, limits.max_depth, options.segment_length);
        if (leaf.terminal_value) {
            tree.complete_terminal(request, *leaf.terminal_value);
            continue;
        }
        const auto nodes = tree.pending_nodes(request);
        SearchPrediction prediction;
        if (leaf.observation.defined()) {
            auto context = evaluate_root(leaf.observation);
            if (!context.evaluate_leaf) throw std::invalid_argument("segment requires a leaf evaluator");
            prediction = context.prediction;
            anchors.emplace(nodes.child, std::move(context));
        } else {
            auto suffix = std::span<const ActionId>(*request).subspan(leaf.anchor_depth);
            prediction = anchors.at(nodes.ancestors.at(leaf.anchor_depth)).evaluate_leaf(suffix);
        }
        tree.complete_leaf(request, prediction, leaf.legal);
    }

    return finish_search_move(env, tree, options.move_temperature(env.move_count()), rng);
}

}  // namespace

RuleLeaf replay_search_leaf(const GoEnv& root, std::span<const ActionId> prefix, int max_depth, int segment, RuleTiming* timing) {
    check_search_board(root);
    if (segment <= 0 || max_depth < 0 || prefix.empty() || (max_depth && prefix.size() > size_t(max_depth)))
        throw std::invalid_argument("invalid segment or search depth");
    using Clock = std::chrono::steady_clock;
    auto previous = timing ? Clock::now() : Clock::time_point{};
    auto record = [&](double RuleTiming::*field) {
        if (timing) {
            auto now = Clock::now();
            timing->*field += std::chrono::duration<double,std::milli>(now-previous).count();
            previous = now;
        }
    };
    GoEnv leaf = root;
    record(&RuleTiming::copy_ms);
    for (auto action : prefix) {
        if (!leaf.play(action)) throw std::logic_error("search prefix violates game rules");
    }
    record(&RuleTiming::play_ms);
    if (auto result = leaf.result()) {
        return {.terminal_value = result->outcome_for(leaf.to_play())};
    }
    const size_t depth = prefix.size();
    const size_t anchor = depth - depth % segment;
    RuleLeaf result{.legal=leaf.legal_actions(), .anchor_depth=anchor};
    record(&RuleTiming::legal_ms);
    if (anchor == depth) {
        result.observation = root_observation(leaf);
        record(&RuleTiming::observation_ms);
    }
    return result;
}

double SelfPlaySearchOptions::move_temperature(int played) const {
    if (played < 0) throw std::invalid_argument("negative move count");
    const auto end = temperature_end.value_or(temperature);
    return end + (temperature-end)*std::exp2(-played/(2.*kSearchBoard.side()));
}

void SelfPlaySearchOptions::validate() const {
    if (budget_mode != SearchBudgetMode::Fixed && budget_mode != SearchBudgetMode::Mixed)
        throw std::invalid_argument("unknown self-play budget mode");
    if (max_depth < 0 || segment_length <= 0 ||
        (temperature_end && !(*temperature_end >= 0 && *temperature_end <= temperature)) ||
        !(noise_fraction >= 0 && noise_fraction <= 1) ||
        !std::isfinite(noise_concentration) || noise_concentration <= 0 ||
        fixed_budget < 1 || fast_budget < 1 || slow_budget <= fast_budget ||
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
    check_search_board(env);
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

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root, SearchLimits limits,
                                                int segment_length) {
    check_search_board(env);
    if (env.result()) {
        return std::nullopt;
    }
    std::mt19937_64 rng;
    return play_current_root(env, evaluate_root, limits, {.temperature=0, .segment_length=segment_length}, rng);
}

std::optional<SearchMoveResult> search_and_play(GoEnv& env, const RootEvaluator& evaluate_root,
                                                SelfPlaySearchOptions options, std::mt19937_64& rng) {
    check_search_board(env);
    if (env.result()) {
        return std::nullopt;
    }
    auto move_rng = rng;
    const auto limits = draw_search_limits(options, move_rng);
    auto result = play_current_root(env, evaluate_root, limits, options, move_rng);
    rng = move_rng;
    return result;
}

}  // namespace xiaqi
