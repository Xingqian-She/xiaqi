#include "training_window/training_window.h"

#include "go_observation/root_observation.h"
#include "training_window/test_games.h"

#include <catch2/catch_test_macros.hpp>

namespace xiaqi {
namespace {

TEST_CASE("four-move example separates a missing policy, terminal value and padding") {
    const auto game = replay_game(test_games::four_moves());
    const auto window = make_training_window(game, 2, 3);
    GoEnv at_root({kBoard9});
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
    GoEnv live({kBoard9});
    std::vector<RecordedMove> moves;
    std::vector<torch::Tensor> expected;
    for (auto action : actions) {
        moves.push_back({action, {}});
        expected.push_back(root_observation(live));
        REQUIRE(live.play(action));
    }
    const auto game = replay_game({.game_id = 2, .rules = {kBoard9}, .move_count = live.move_count(),
                                   .black_result = live.result().value().black_result,
                                   .record_text = serialize_record_text(kBoard9, moves)});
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
    const auto game = replay_game(test_games::truncated_passes());
    const auto root_only = make_training_window(game, 0, 0);
    CHECK(root_only.actions.numel() == 0);
    CHECK(root_only.action_length == 0);
    CHECK(root_only.policy_mask.item<bool>());
    CHECK(root_only.value_mask.item<bool>());
    CHECK(root_only.policy_target[0][81].item<float>() == 0.5f);
    CHECK(root_only.policy_target[0][0].item<float>() == 0.5f);
    const auto wide_total = make_training_window(game, 0, 0, {.min_policy_visits = 8589934590LL});
    CHECK(wide_total.policy_mask.item<bool>());
    const auto one = make_training_window(game, 0, 1);
    CHECK(one.policy_mask.all().item<bool>());
    CHECK(one.policy_target[1][0].item<float>() == 1.0f);
    CHECK(one.value_target[1].item<float>() == 1.0f);
}

TEST_CASE("terminal supervision follows the resigning player and includes draws") {
    const auto resignation = replay_game({.game_id = 4, .rules = {kBoard9}, .move_count = 1, .black_result = 1,
                                          .end_reason = EndReason::Resignation, .record_text = "0"});
    const auto window = make_training_window(resignation, 0, 2);
    CHECK(window.action_length == 1);
    CHECK(torch::equal(window.actions, torch::zeros({2}, torch::kInt64)));
    CHECK(torch::equal(window.value_target, torch::tensor({1.f, -1.f, 0.f})));
    CHECK(torch::equal(window.value_mask, torch::tensor({true, true, false})));
    const auto draw = replay_game({.game_id = 5, .rules = {.board_size = kBoard9, .komi = 0}, .move_count = 2,
                                   .black_result = 0, .record_text = "81\n81"});
    const auto drawn = make_training_window(draw, 0, 2);
    CHECK(drawn.value_mask.all().item<bool>());
    CHECK(drawn.value_target.count_nonzero().item<int>() == 0);
}

TEST_CASE("only policy supervision depends on the sum of root visits") {
    const auto game = replay_game({.game_id = 6, .rules = {kBoard9}, .move_count = 4, .black_result = -1,
                                   .record_text = "40 40:70 31:30\n41 41:150 22:450\n81\n81 81:601"});
    const auto fixed = make_training_window(game, 0, 5);
    const auto mixed = make_training_window(game, 0, 5, {.min_policy_visits = 600});
    CHECK(torch::equal(fixed.policy_mask, torch::tensor({true, true, false, true, false, false})));
    CHECK(torch::equal(mixed.policy_mask, torch::tensor({false, true, false, true, false, false})));
    auto policies = torch::zeros({6, kBoard9.action_count()}, torch::kFloat32);
    policies[1][41] = 0.25f;
    policies[1][22] = 0.75f;
    policies[3][kBoard9.pass()] = 1.0f;
    CHECK(torch::equal(mixed.policy_target, policies));
    CHECK(torch::equal(mixed.actions, torch::tensor({40, 41, 81, 81, 0}, torch::kInt64)));
    CHECK(torch::equal(mixed.value_target, torch::tensor({-1.f, 1.f, -1.f, 1.f, -1.f, 0.f})));
    const auto real = torch::tensor({true, true, true, true, true, false});
    CHECK(torch::equal(mixed.value_mask, real));
}

TEST_CASE("a move-limit win has identical supervision across different winning margins") {
    for (double komi : {78., 51., 7.5}) {
        const auto game = replay_game({.game_id = 7, .rules = {.board_size = kBoard9, .komi = komi, .max_moves = 1}, .move_count = 1,
                                       .black_result = 1, .end_reason = EndReason::MoveLimit, .record_text = "0"});
        CHECK(game.result().black_margin == 81.0 - komi);
        const auto window = make_training_window(game, 0, 2);
        CHECK(torch::equal(window.value_target, torch::tensor({1.f, -1.f, 0.f})));
        CHECK(torch::equal(window.value_mask, torch::tensor({true, true, false})));
    }
}

TEST_CASE("all eight views agree with live replay for all history planes, future actions and policies") {
    const auto game = replay_game(test_games::eight_views());
    for (const auto symmetry : kBoardSymmetries) {
        CAPTURE(static_cast<int>(symmetry));
        const auto mapping = kBoard9.action_permutation(symmetry);
        const auto window = make_training_window(game, 8, 6, {.symmetry = symmetry});
        GoEnv transformed({kBoard9});
        for (const auto& move : game.moves().first(8)) {
            REQUIRE(transformed.play(mapping[move.action]));
        }
        CHECK(torch::equal(window.root_observation, root_observation(transformed)));
        CHECK(window.action_length == 4);
        CHECK(torch::equal(window.actions, torch::tensor({mapping[0], mapping[2], kBoard9.pass(), kBoard9.pass(), 0, 0}, torch::kInt64)));
        auto policies = torch::zeros({7, kBoard9.action_count()}, torch::kFloat32);
        policies[0][mapping[0]] = 0.75f;
        policies[0][kBoard9.pass()] = 0.25f;
        policies[1][mapping[2]] = 1.0f;
        policies[2][kBoard9.pass()] = 0.75f;
        policies[2][mapping[11]] = 0.25f;
        CHECK(torch::equal(window.policy_target, policies));
    }
}

TEST_CASE("all board sizes align captures, action 81, A1, pass and policy under eight symmetries") {
    for (int n : kBoardSides) {
        const BoardSize size{n};
        const int pass = n * n;
        const int corner = pass - 1;
        const std::vector<RecordedMove> moves{
            {corner - n, {}}, {corner, {}}, {corner - 1, {}}, {pass, {}},
            {n + 1, {}}, {2 * n + 3, {}}, {3 * n + 2, {}}, {4 * n + 4, {}},
            {81, {{81, 3}, {0, 1}}}, {0, {{0, 1}, {pass, 3}}},
            {pass, {{pass, 1}, {2 * n + 1, 3}}}, {pass, {}}};
        const auto game = replay_game({.game_id = 1, .rules = {size}, .move_count = 12,
                                       .black_result = -1, .record_text = serialize_record_text(size, moves)});
        for (auto symmetry : kBoardSymmetries) {
            CAPTURE(n, static_cast<int>(symmetry));
            const auto map = size.action_permutation(symmetry);
            const auto window = make_training_window(game, 8, 5, {.symmetry = symmetry});
            GoEnv transformed({size});
            for (auto& move : game.moves().first(8)) {
                REQUIRE(transformed.play(map[move.action]));
            }
            CHECK(window.root_observation.sizes().vec() == std::vector<int64_t>{18, n, n});
            CHECK(torch::equal(window.root_observation, root_observation(transformed)));
            CHECK(window.action_length == 4);
            CHECK(torch::equal(window.actions, torch::tensor({map[81], map[0], pass, pass, 0}, torch::kInt64)));
            auto expected = torch::zeros({6, pass + 1}, torch::kFloat32);
            expected[0][map[81]] = 0.75f;
            expected[0][map[0]] = 0.25f;
            expected[1][map[0]] = 0.25f;
            expected[1][pass] = 0.75f;
            expected[2][pass] = 0.25f;
            expected[2][map[2 * n + 1]] = 0.75f;
            CHECK(torch::equal(window.policy_target, expected));
            CHECK(torch::equal(window.policy_mask, torch::tensor({true, true, true, false, false, false})));
            CHECK(torch::equal(window.value_mask, torch::tensor({true, true, true, true, true, false})));
            CHECK(torch::equal(window.value_target, torch::tensor({-1.f, 1.f, -1.f, 1.f, -1.f, 0.f})));
        }
    }
}

TEST_CASE("invalid roots and negative depths fail explicitly") {
    const auto game = replay_game({.game_id = 1, .rules = {kBoard9}, .move_count = 2, .black_result = -1, .record_text = "81\n81"});
    CHECK_THROWS_AS(make_training_window(game, -1, 0), std::out_of_range);
    CHECK_THROWS_AS(make_training_window(game, 2, 1), std::out_of_range);
    CHECK_THROWS_AS(make_training_window(game, 0, -1), std::invalid_argument);
    CHECK_THROWS_AS(make_training_window(game, 0, 0, {.min_policy_visits = 0}), std::invalid_argument);
    CHECK_THROWS_AS(make_training_window(game, 0, 0, {.symmetry = static_cast<BoardSymmetry>(8)}), std::out_of_range);
    const auto empty = replay_game({.game_id = 2, .rules = {kBoard9}, .black_result = -1, .end_reason = EndReason::Resignation});
    CHECK_THROWS_AS(make_training_window(empty, 0, 0), std::out_of_range);
}

}  // namespace
}  // namespace xiaqi
