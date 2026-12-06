#include "training_window/training_window.h"

#include "go_observation/root_observation.h"

#include <catch2/catch_test_macros.hpp>

namespace xiaqi {
namespace {

TEST_CASE("four-move example separates a missing policy, terminal value and padding") {
    const auto game = replay_game({.game_id = 1, .move_count = 4, .black_result = -1,
                                   .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"});
    const auto window = make_training_window(game, 2, 3);
    GoEnv at_root;
    REQUIRE(at_root.play(40));
    REQUIRE(at_root.play(41));
    CHECK(torch::equal(window.root_observation, root_observation(at_root)));
    CHECK(window.action_length == 2);
    CHECK(torch::equal(window.actions, torch::tensor({81, 81, 0}, torch::kInt64)));
    CHECK(torch::equal(window.policy_mask, torch::tensor({true, false, false, false})));
    CHECK(torch::equal(window.value_mask, torch::tensor({true, true, true, false})));
    CHECK(torch::equal(window.value_target, torch::tensor({-1.f, 1.f, -1.f, 0.f})));
    auto expected = torch::zeros({4, 82}, torch::kFloat32);
    expected[0][81] = 0.9f;
    expected[0][31] = 0.1f;
    CHECK(torch::equal(window.policy_target, expected));
}

TEST_CASE("each historical root matches live play across a capture, passes and more than eight frames") {
    const std::vector<ActionId> actions{9, 0, 1, 81, 40, 41, 20, 21, 60, 61, 81, 81};
    GoEnv live;
    std::vector<RecordedMove> moves;
    std::vector<torch::Tensor> expected;
    for (auto action : actions) {
        moves.push_back({action, {}});
        expected.push_back(root_observation(live));
        REQUIRE(live.play(action));
    }
    const auto game = replay_game({.game_id = 2, .move_count = live.move_count(),
                                   .black_result = live.result().value().black_result,
                                   .record_text = serialize_record_text(moves)});
    for (int t = 0; t < live.move_count(); ++t) {
        CAPTURE(t);
        const auto window = make_training_window(game, t, live.move_count() - t);
        CHECK(torch::equal(window.root_observation, expected[t]));
        CHECK(window.action_length == live.move_count() - t);
        CHECK_FALSE(window.policy_mask.any().item<bool>());
        CHECK(window.policy_target.count_nonzero().item<int>() == 0);
        CHECK(window.value_mask.all().item<bool>());
        CHECK(window.actions[0].item<int>() == actions[t]);
    }
}

TEST_CASE("K zero and the last depth before terminal both retain policy supervision") {
    const auto game = replay_game({.game_id = 3, .move_count = 2, .black_result = -1,
                                   .record_text = "81 81:4294967295 0:4294967295\n81 0:2"});
    const auto root_only = make_training_window(game, 0, 0);
    CHECK(root_only.actions.numel() == 0);
    CHECK(root_only.action_length == 0);
    CHECK(root_only.policy_mask.item<bool>());
    CHECK(root_only.value_mask.item<bool>());
    CHECK(root_only.policy_target[0][81].item<float>() == 0.5f);
    CHECK(root_only.policy_target[0][0].item<float>() == 0.5f);
    const auto one = make_training_window(game, 0, 1);
    CHECK(one.policy_mask.all().item<bool>());
    CHECK(one.policy_target[1][0].item<float>() == 1.0f);
    CHECK(one.value_target[1].item<float>() == 1.0f);
}

TEST_CASE("terminal supervision follows the resigning player and includes draws") {
    const auto resignation = replay_game({.game_id = 4, .move_count = 1, .black_result = 1,
                                          .end_reason = EndReason::Resignation, .record_text = "0"});
    const auto window = make_training_window(resignation, 0, 2);
    CHECK(window.action_length == 1);
    CHECK(torch::equal(window.actions, torch::zeros({2}, torch::kInt64)));
    CHECK(torch::equal(window.value_target, torch::tensor({1.f, -1.f, 0.f})));
    CHECK(torch::equal(window.value_mask, torch::tensor({true, true, false})));
    const auto draw = replay_game({.game_id = 5, .rules = {.komi = 0}, .move_count = 2,
                                   .black_result = 0, .record_text = "81\n81"});
    const auto drawn = make_training_window(draw, 0, 2);
    CHECK(drawn.value_mask.all().item<bool>());
    CHECK(drawn.value_target.count_nonzero().item<int>() == 0);
}

TEST_CASE("invalid roots and negative depths fail explicitly") {
    const auto game = replay_game({.game_id = 1, .move_count = 2, .black_result = -1, .record_text = "81\n81"});
    CHECK_THROWS_AS(make_training_window(game, -1, 0), std::out_of_range);
    CHECK_THROWS_AS(make_training_window(game, 2, 1), std::out_of_range);
    CHECK_THROWS_AS(make_training_window(game, 0, -1), std::invalid_argument);
    const auto empty = replay_game({.game_id = 2, .black_result = -1, .end_reason = EndReason::Resignation});
    CHECK_THROWS_AS(make_training_window(empty, 0, 0), std::out_of_range);
}

}  // namespace
}  // namespace xiaqi
