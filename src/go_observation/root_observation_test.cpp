#include "go_observation/root_observation.h"

#include "go_env/go_env.h"

#include <catch2/catch_test_macros.hpp>

namespace xiaqi {

TEST_CASE("observation_board_size accepts only single supported CPU roots") {
    for (int n : kBoardSides) {
        BoardSize size{n};
        CHECK(observation_board_size(root_observation(GoEnv({size}))) == size);
    }
    for (auto obs : {torch::Tensor{}, torch::zeros({18,10,10}), torch::zeros({18,13,9}),
                     torch::zeros({17,13,13}), torch::zeros({18,9,9},torch::kFloat64)})
        CHECK_THROWS_AS(observation_board_size(obs), std::invalid_argument);
}

TEST_CASE("a historical prefix uses its last board and the supplied turn") {
    GoEnv env({kBoard9});
    REQUIRE(env.play(40));
    const auto expected = root_observation(env);
    REQUIRE(env.play(41));
    const auto earlier = env.board_history().first(2);
    CHECK(torch::equal(root_observation(kBoard9, earlier, Player::White), expected));
    CHECK_THROWS_AS(root_observation(kBoard9, {}, Player::Black), std::invalid_argument);
    CHECK_THROWS_AS(root_observation(BoardSize{13}, earlier, Player::White), std::invalid_argument);
    const std::array mixed{Board(361), Board(81)};
    CHECK_THROWS_AS(root_observation(kBoard9, mixed, Player::Black), std::invalid_argument);
}

TEST_CASE("empty board has float32 CPU planes with black to play") {
    const auto observation = root_observation(GoEnv({kBoard9}));
    const std::vector<std::int64_t> shape{18, 9, 9};
    CHECK(observation.sizes().vec() == shape);
    CHECK(observation.is_cpu());
    CHECK(observation.is_contiguous());
    CHECK(observation.scalar_type() == torch::kFloat32);
    CHECK(observation.slice(0, 0, 16).count_nonzero().item<int>() == 0);
    CHECK(observation[16].eq(1).all().item<bool>());
    CHECK(observation[17].eq(0).all().item<bool>());
}

TEST_CASE("captures preserve the older stone and encode every frame from the current turn") {
    GoEnv env({kBoard9});
    REQUIRE(env.play(9));  // A2
    REQUIRE(env.play(0));  // A1
    REQUIRE(env.play(1));  // B1 提白 A1，轮白
    const auto observation = root_observation(env);
    auto expected = torch::zeros_like(observation);
    auto planes = expected.accessor<float, 3>();
    planes[1][1][0] = 1;  // 当前黑 A2、B1
    planes[1][0][1] = 1;
    planes[2][0][0] = 1;  // 上一帧白 A1、黑 A2
    planes[3][1][0] = 1;
    planes[5][1][0] = 1;  // 两手前黑 A2
    expected[17].fill_(1);
    REQUIRE(torch::equal(observation, expected));

    REQUIRE(env.play(kBoard9.pass()));
    const auto after_pass = root_observation(env);
    CHECK(torch::equal(after_pass[0], observation[1]));
    CHECK(torch::equal(after_pass[1], observation[0]));
    CHECK(torch::equal(after_pass[2], after_pass[0]));
    CHECK(torch::equal(after_pass[3], after_pass[1]));
    CHECK(after_pass[5][0][0].item<float>() == 1);
    CHECK(after_pass[16].eq(1).all().item<bool>());
    CHECK(after_pass[17].eq(0).all().item<bool>());
    CHECK(torch::equal(observation, expected));

    REQUIRE(env.play(kBoard9.pass()));
    REQUIRE(env.result().has_value());
    const auto terminal = root_observation(env);
    CHECK(torch::equal(terminal[1], observation[1]));
    CHECK(terminal[17].eq(1).all().item<bool>());
}

TEST_CASE("only the most recent eight positions enter the observation") {
    GoEnv env({kBoard9});
    // 黑从 A1 向右，白从 J9 向左，每手增加一子。
    for (ActionId action : {0, 80, 1, 79, 2, 78, 3, 77, 4, 76}) {
        REQUIRE(env.play(action));
    }
    const auto observation = root_observation(env);
    for (int age = 0; age < 8; ++age) {
        CAPTURE(age);
        const int moves_on_board = 10 - age;
        CHECK(observation[2 * age].sum().item<int>() == (moves_on_board + 1) / 2);
        CHECK(observation[2 * age + 1].sum().item<int>() == moves_on_board / 2);
    }
    CHECK(observation[14][0][1].item<float>() == 1);  // 最老帧是第 3 手黑 B1 后
    CHECK(observation[15][8][7].item<float>() == 0);  // 白 H9 在第 4 手
}

TEST_CASE("each observation owns writable storage independent of the game and other observations") {
    GoEnv env({kBoard9});
    REQUIRE(env.play(40));
    auto first = root_observation(env);
    const auto second = root_observation(env);
    first.zero_();
    CHECK(second[1][4][4].item<float>() == 1);
    CHECK(second[17].eq(1).all().item<bool>());
    CHECK(torch::equal(second, root_observation(env)));
    CHECK(env.board()[40] == Player::Black);
}

}  // namespace xiaqi
