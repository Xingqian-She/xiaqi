#include "search_move/search_move.h"
#include "training_window/training_window.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace xiaqi {
namespace {

RootEvaluator fixed_priors(float a1, float pass) {
    SearchPrediction prediction{kBoard9};
    prediction.priors[0] = a1;
    prediction.priors[kBoard9.pass()] = pass;
    return [prediction](const torch::Tensor&) {
        return RootEvaluation{prediction, [prediction](std::span<const ActionId>) { return prediction; }};
    };
}

TEST_CASE("fixed self-play, GTP and evaluation each use the budget assigned to their root") {
    const auto evaluate = fixed_priors(1, 4);
    std::mt19937_64 rng(42);
    GoEnv selfplay({kBoard9});
    const auto result = search_and_play(selfplay, evaluate, {.max_depth = 1}, rng);
    REQUIRE(result);
    CHECK(result->budget == 600);
    REQUIRE(result->move.visits.size() == 2);
    CHECK(result->move.visits[0].count + result->move.visits[1].count == 600);

    const SearchLimits gtp{.budget = 7, .max_depth = 1};
    const SearchLimits evaluation{.budget = 13, .max_depth = 2};
    for (const auto limits : {gtp, evaluation}) {
        // 空盘双停和棋，与此处固定的零估值相等，单独检查预算和先验。
        GoEnv env({.board_size = kBoard9, .komi=0});
        const auto move = search_and_play(env, evaluate, limits);
        REQUIRE(move);
        CHECK(move->budget == limits.budget);
        REQUIRE(move->move.visits.size() == 2);
        CHECK(move->move.visits[0].count + move->move.visits[1].count == limits.budget);
        CHECK(move->move.visits[1].count > move->move.visits[0].count);
        CHECK(move->move.action == kBoard9.pass());
    }
}

TEST_CASE("temperature samples the expected weights while the record keeps one and four visits") {
    const auto evaluate = fixed_priors(1, 4);
    const std::array raw{RootVisit{0, 1}, RootVisit{kBoard9.pass(), 4}};
    for (const double temperature : {1.0, 2.0}) {
        CAPTURE(temperature);
        SelfPlaySearchOptions options{.max_depth = 1, .fixed_budget = 5};
        if (temperature == 2) {
            options.temperature = 2;
        }
        const std::array weights{1.0, temperature == 1 ? 4.0 : 2.0};
        std::discrete_distribution<int> expected(weights.begin(), weights.end());
        std::mt19937_64 rng(1907), reference_rng(1907);
        int a1_moves = 0;
        for (int i = 0; i < 64; ++i) {
            GoEnv env({kBoard9});
            const auto result = search_and_play(env, evaluate, options, rng);
            REQUIRE(result);
            CHECK(std::ranges::equal(result->move.visits, raw));
            CHECK(result->move.action == (expected(reference_rng) == 0 ? 0 : kBoard9.pass()));
            a1_moves += result->move.action == 0;
        }
        CHECK(a1_moves > 0);
        CHECK(a1_moves < 64);
    }
}

TEST_CASE("zero temperature resolves visit ties by action ID and very small temperatures stay finite") {
    std::mt19937_64 rng(51);
    const auto initial = rng;
    GoEnv tied({kBoard9});
    const auto greedy = search_and_play(tied, fixed_priors(1, 1),
                                        {.max_depth = 1, .fixed_budget = 2, .temperature = 0}, rng);
    REQUIRE(greedy);
    CHECK(greedy->move == RecordedMove{0, {{0, 1}, {kBoard9.pass(), 1}}});
    CHECK((rng == initial));

    GoEnv peaked({kBoard9});
    const auto sampled = search_and_play(peaked, fixed_priors(1, 4),
                                         {.max_depth = 1, .fixed_budget = 5,
                                          .temperature = std::numeric_limits<double>::min()}, rng);
    REQUIRE(sampled);
    CHECK(sampled->move == RecordedMove{kBoard9.pass(), {{0, 1}, {kBoard9.pass(), 4}}});
}

TEST_CASE("each mixed root draws once and its recorded budget determines the training mask") {
    const auto evaluate = fixed_priors(0, 1);
    const SelfPlaySearchOptions options{.max_depth = 1, .budget_mode = SearchBudgetMode::Mixed, .temperature = 0};
    std::mt19937_64 rng(0), reference_rng(0);
    std::bernoulli_distribution slow(0.25);
    bool saw_both_in_one_game = false;
    for (GameId id = 1; id <= 8; ++id) {
        GoEnv env({kBoard9});
        std::vector<RecordedMove> moves;
        std::array<int, 2> budgets;
        for (int& budget : budgets) {
            budget = slow(reference_rng) ? 600 : 100;
            const auto result = search_and_play(env, evaluate, options, rng);
            REQUIRE(result);
            CHECK(result->budget == budget);
            CHECK(result->move == RecordedMove{kBoard9.pass(), {{kBoard9.pass(), static_cast<std::uint32_t>(budget)}}});
            moves.push_back(result->move);
        }
        CHECK_FALSE(search_and_play(env, evaluate, options, rng));
        CHECK((rng == reference_rng));
        const auto game = replay_game({.game_id = id, .rules = {kBoard9}, .move_count = 2, .black_result = -1,
                                       .record_text = serialize_record_text(kBoard9, moves)});
        const auto window = make_training_window(game, 0, 2, {.min_policy_visits = kSlowSearchBudget});
        for (int t = 0; t < 2; ++t) {
            CHECK(window.policy_mask[t].item<bool>() == (budgets[t] == 600));
            CHECK(window.value_mask[t].item<bool>());
        }
        saw_both_in_one_game = saw_both_in_one_game || budgets[0] != budgets[1];
    }
    CHECK(saw_both_in_one_game);
}

TEST_CASE("a failed self-play search preserves the game and RNG for the next attempt") {
    GoEnv env({kBoard9});
    std::mt19937_64 rng(97);
    const auto initial = rng;
    const auto evaluate = fixed_priors(1, 4);
    const SelfPlaySearchOptions mixed{.max_depth = 1, .budget_mode = SearchBudgetMode::Mixed};
    for (const double bad : {-0.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        CHECK_THROWS_AS(search_and_play(env, evaluate, {.max_depth = 1, .temperature = bad}, rng),
                        std::invalid_argument);
    }
    CHECK_THROWS_AS(search_and_play(env, evaluate, {.max_depth = 1, .fixed_budget = -1}, rng), std::invalid_argument);
    CHECK_THROWS_AS(search_and_play(env, evaluate, {.max_depth = -1}, rng), std::invalid_argument);
    CHECK_THROWS_AS(search_and_play(env, evaluate, {.segment_length = 0}, rng), std::invalid_argument);
    CHECK_THROWS_AS(search_and_play(env, evaluate, {.max_depth = 1, .budget_mode = static_cast<SearchBudgetMode>(9)}, rng),
                    std::invalid_argument);
    const RootEvaluator fail_on_leaf = [](const torch::Tensor&) {
        SearchPrediction root{kBoard9};
        root.priors[kBoard9.pass()] = 1;
        return RootEvaluation{root, [](std::span<const ActionId>) -> SearchPrediction {
            throw std::runtime_error("model evaluation failed");
        }};
    };
    CHECK_THROWS_AS(search_and_play(env, fail_on_leaf, mixed, rng), std::runtime_error);
    CHECK((rng == initial));
    CHECK(env.move_count() == 0);
    GoEnv clean_env({kBoard9});
    auto clean_rng = initial;
    const auto retry = search_and_play(env, evaluate, mixed, rng);
    const auto clean = search_and_play(clean_env, evaluate, mixed, clean_rng);
    REQUIRE(retry);
    REQUIRE(clean);
    CHECK(retry->budget == clean->budget);
    CHECK(retry->move == clean->move);
    CHECK(std::ranges::equal(env.board(), clean_env.board()));
    CHECK((rng == clean_rng));
}

TEST_CASE("move temperature decays in real moves independently of tree depth") {
    SelfPlaySearchOptions opts;
    opts.temperature_end = .5;
    for (int n : kBoardSides) {
        BoardSize size{n};
        CHECK(opts.move_temperature(size, 0) == 1);
        CHECK(opts.move_temperature(size, 2*n) == .75);
        CHECK(opts.move_temperature(size, 4*n) == .625);
    }
    CHECK_THROWS_AS(opts.move_temperature(kBoard9, -1),std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
