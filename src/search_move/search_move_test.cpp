#include "search_move/search_move.h"
#include "game_replay/game_replay.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace xiaqi {
namespace {

SearchPrediction pass_prediction(float value = 0) {
    SearchPrediction prediction{.value = value};
    prediction.priors[kPass] = 1;
    return prediction;
}

TEST_CASE("two searched passes rebuild fresh roots and replay from the exact recorded visits") {
    GoEnv env;
    std::weak_ptr<Player> previous_context;
    std::vector<Player> roots, leaves;
    const RootEvaluator evaluate = [&](const torch::Tensor& observation) {
        CHECK(previous_context.expired());
        REQUIRE(observation.sizes().vec() == std::vector<std::int64_t>{18, 9, 9});
        CHECK(observation.is_cpu());
        CHECK(observation.scalar_type() == torch::kFloat32);
        const bool black = observation[16][0][0].item<float>() == 1;
        CHECK(observation[17][0][0].item<float>() == (black ? 0 : 1));
        auto context = std::make_shared<Player>(black ? Player::Black : Player::White);
        previous_context = context;
        roots.push_back(*context);
        return RootEvaluation{pass_prediction(black ? 0.25f : -0.5f), [&, context](std::span<const ActionId> prefix) {
            REQUIRE(prefix.size() == 1);
            CHECK(prefix.front() == kPass);
            leaves.push_back(*context);
            return pass_prediction(1);
        }};
    };

    std::vector<RecordedMove> moves;
    for (const Player player : {Player::Black, Player::White}) {
        const auto result = search_and_play(env, evaluate, {.budget = 1, .max_depth = 1});
        REQUIRE(result);
        CHECK(result->budget == 1);
        CHECK(result->root_player == player);
        CHECK(result->root_value == (player == Player::Black ? 0.25f : -0.5f));
        CHECK(previous_context.expired());
        moves.push_back(result->move);
    }
    CHECK_FALSE(search_and_play(env, evaluate, {.budget = 1, .max_depth = 1}));
    CHECK(std::ranges::equal(roots, std::array{Player::Black, Player::White}));
    CHECK(std::ranges::equal(leaves, roots));
    const auto text = serialize_record_text(moves);
    CHECK(text == "81 81:1\n81 81:1");
    const auto game = replay_game({.game_id = 1, .move_count = 2, .black_result = -1, .record_text = text});
    CHECK(game.result().reason == EndReason::TwoPasses);
    CHECK(game.result().black_margin == -7);
    CHECK(std::ranges::equal(moves, game.moves()));
}

TEST_CASE("a real root records all positive legal counts in action order before playing") {
    GoEnv env;
    for (ActionId action : {9, 0, kPass, 2, kPass, 10, 1}) {
        REQUIRE(env.play(action));
    }
    REQUIRE_FALSE(env.is_legal(0));
    REQUIRE_FALSE(env.is_legal(1));
    const RootEvaluator evaluate = [](const torch::Tensor& observation) {
        CHECK(observation[1][0][1].item<float>() == 1);  // 待白实走，B1 是黑子。
        SearchPrediction prediction;
        prediction.priors[0] = 100;
        prediction.priors[1] = 100;
        prediction.priors[40] = prediction.priors[kPass] = 1;
        return RootEvaluation{prediction, [](std::span<const ActionId>) { return pass_prediction(); }};
    };
    const auto result = search_and_play(env, evaluate, {.budget = 2, .max_depth = 1});
    REQUIRE(result);
    CHECK(result->move == RecordedMove{40, {{40, 1}, {kPass, 1}}});
    CHECK(env.board()[40] == Player::White);
    CHECK(env.move_count() == 8);
}

TEST_CASE("one root and one evaluated leaf deliver the full depth-one budget") {
    GoEnv env;
    int roots = 0, leaves = 0;
    const RootEvaluator evaluate = [&](const torch::Tensor&) {
        ++roots;
        return RootEvaluation{pass_prediction(), [&](std::span<const ActionId>) {
            ++leaves;
            return pass_prediction();
        }};
    };
    const auto result = search_and_play(env, evaluate, {.budget = 400, .max_depth = 1});
    REQUIRE(result);
    CHECK(roots == 1);
    CHECK(leaves == 1);
    CHECK(result->move == RecordedMove{kPass, {{kPass, 400}}});
}

TEST_CASE("configuration and prediction failures leave the real game available for retry") {
    GoEnv env;
    int roots = 0, leaves = 0;
    const RootEvaluator failing = [&](const torch::Tensor&) {
        ++roots;
        return RootEvaluation{pass_prediction(), [&](std::span<const ActionId>) {
            if (++leaves == 2) {
                throw std::runtime_error("leaf evaluation failed");
            }
            return pass_prediction();
        }};
    };
    const SearchLimits limits{.budget = 2, .max_depth = 2};
    CHECK_THROWS_AS(search_and_play(env, {}, limits), std::invalid_argument);
    CHECK_THROWS_AS(search_and_play(env, failing, {0, 1}), std::invalid_argument);
    CHECK(roots == 0);
    CHECK_THROWS_AS(search_and_play(env, failing, limits), std::runtime_error);
    CHECK(leaves == 2);
    CHECK(env.move_count() == 0);
    CHECK(env.to_play() == Player::Black);
    CHECK(env.board_history().size() == 1);
    REQUIRE(search_and_play(env, failing, limits));
    CHECK(env.move_count() == 1);
    CHECK(env.to_play() == Player::White);
}

}  // namespace
}  // namespace xiaqi
