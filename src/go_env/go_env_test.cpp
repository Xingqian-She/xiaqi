#include "go_env/go_env.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace xiaqi {
namespace {

ActionId vertex(std::string_view text) {
    const auto action = parse_gtp_vertex(text);
    REQUIRE(action.has_value());
    return *action;
}

void play_line(GoEnv& env, std::string_view line) {
    std::istringstream input{std::string(line)};
    for (std::string token; input >> token;) {
        CAPTURE(token, env.move_count());
        REQUIRE(env.play(vertex(token)));
    }
}

void check_rejected(GoEnv& env, ActionId action) {
    CAPTURE(action);
    const Player turn = env.to_play();
    const auto view = env.board_history();
    const std::vector<Board> before(view.begin(), view.end());
    const auto legal = env.legal_actions();
    CHECK(std::ranges::find(legal, action) == legal.end());
    CHECK_FALSE(env.is_legal(action));
    CHECK_FALSE(env.play(action));
    CHECK(env.to_play() == turn);
    CHECK(std::ranges::equal(before, env.board_history()));
}

void check_score(const GoEnv& env, EndReason reason, int black_result, double margin) {
    const auto result = env.result();
    REQUIRE(result.has_value());
    CHECK(result->reason == reason);
    CHECK(result->black_result == black_result);
    CHECK(result->black_margin == margin);
    CHECK(result->outcome_for(Player::Black) == black_result);
    CHECK(result->outcome_for(Player::White) == -black_result);
}

TEST_CASE("black starts on an empty board with all 82 actions") {
    GoEnv env;
    REQUIRE(env.board_history().size() == 1);
    CHECK(env.board() == Board{});
    CHECK(env.to_play() == Player::Black);
    CHECK(env.move_count() == 0);
    CHECK_FALSE(env.result());
    const auto legal = env.legal_actions();
    REQUIRE(legal.size() == kActionCount);
    for (ActionId action = 0; action < kActionCount; ++action) {
        CHECK(legal[action] == action);
        CHECK(env.is_legal(action));
    }
    check_rejected(env, -1);
    check_rejected(env, kActionCount);
}

TEST_CASE("occupied points and multi-stone suicide leave the position intact") {
    GoEnv env;
    play_line(env, "A1 A2 J9 C1 J8 B2");
    check_rejected(env, vertex("A1"));
    check_rejected(env, vertex("B1"));
    CHECK(env.board()[vertex("A1")] == Player::Black);
    CHECK_FALSE(env.result());
}

TEST_CASE("one play captures two enemy groups and gains its only liberties") {
    GoEnv env;
    play_line(env, "C1 B1 A3 A2 B2 J9");
    REQUIRE(env.is_legal(vertex("A1")));
    play_line(env, "A1");
    CHECK(env.board()[vertex("A1")] == Player::Black);
    CHECK_FALSE(env.board()[vertex("B1")]);
    CHECK_FALSE(env.board()[vertex("A2")]);
    CHECK(env.board()[vertex("J9")] == Player::White);
    CHECK(env.to_play() == Player::White);
}

TEST_CASE("a corner move is suicide until it captures the chain touching it on two sides") {
    GoEnv env;
    const ActionId corner = vertex("A1");
    play_line(env, "A3 A2 B3 B2 C2 B1");
    // 白 A2、B2、B1 连成一块。黑若下 A1，这块白棋在 C1 还有气。
    check_rejected(env, corner);

    play_line(env, "C1 pass");
    const Board before_capture = env.board();
    const auto legal = env.legal_actions();
    CHECK(std::ranges::find(legal, corner) != legal.end());
    CHECK(env.is_legal(corner));
    REQUIRE(env.play(corner));

    CHECK(env.board()[corner] == Player::Black);
    for (const auto captured : {"A2", "B2", "B1"}) {
        CAPTURE(captured);
        const ActionId point = vertex(captured);
        CHECK(before_capture[point] == Player::White);
        CHECK_FALSE(env.board()[point]);
    }
    CHECK(env.move_count() == 9);
}

TEST_CASE("capture removes the whole connected chain") {
    GoEnv env;
    play_line(env, "A2 A1 J9 B1 B2 H9 C1");
    CHECK_FALSE(env.board()[vertex("A1")]);
    CHECK_FALSE(env.board()[vertex("B1")]);
    CHECK(env.board()[vertex("C1")] == Player::Black);
}

TEST_CASE("ko blocks immediate recapture and allows recapture after a threat and reply") {
    GoEnv env;
    play_line(env, "A2 A1 pass C1 pass B2 B1");
    CHECK_FALSE(env.board()[vertex("A1")]);
    check_rejected(env, vertex("A1"));
    play_line(env, "J9 H9 A1");
    CHECK(env.board()[vertex("A1")] == Player::White);
    CHECK_FALSE(env.board()[vertex("B1")]);
}

TEST_CASE("positional superko finds a three-ko cycle beyond eight frames with opposite turn") {
    GoEnv env;
    play_line(env, "A2 A1 J2 J1 A9 A8 C9 C1 B8 B2 pass G1 pass H2");
    REQUIRE(env.move_count() == 14);
    REQUIRE(env.to_play() == Player::Black);
    const Board at_ply_14 = env.board();

    play_line(env, "B1 pass H1 B9 pass A1 pass J1");
    REQUIRE(env.move_count() == 22);
    REQUIRE(env.to_play() == Player::Black);
    Board after_recapture = env.board();
    after_recapture[vertex("A9")] = Player::Black;
    after_recapture[vertex("B9")].reset();
    REQUIRE(after_recapture == at_ply_14);
    // 黑回提后应轮白，与第 14 手后的执子方相反。位置超级劫只比较棋子。
    const auto recent = env.board_history().last(8);
    REQUIRE(std::ranges::find(recent, at_ply_14) == recent.end());
    check_rejected(env, vertex("A9"));
}

TEST_CASE("two passes on an empty board award only komi and close the game") {
    GoEnv env;
    REQUIRE(env.play(kPass));
    CHECK(env.to_play() == Player::White);
    CHECK_FALSE(env.result());
    check_rejected(env, -1);
    REQUIRE(env.is_legal(kPass));
    REQUIRE(env.play(kPass));
    REQUIRE(env.board_history().size() == 3);
    CHECK(env.move_count() == 2);
    CHECK(env.to_play() == Player::Black);
    CHECK(std::ranges::all_of(env.board_history(), [](const Board& board) { return board == Board{}; }));
    check_score(env, EndReason::TwoPasses, -1, -7.0);
    CHECK(env.legal_actions().empty());
    check_rejected(env, kPass);
    check_rejected(env, vertex("E5"));
    CHECK_FALSE(env.resign());
    check_score(env, EndReason::TwoPasses, -1, -7.0);

    GoEnv even({.komi = 0});
    play_line(even, "pass pass");
    check_score(even, EndReason::TwoPasses, 0, 0.0);
}

TEST_CASE("area scoring counts stones and single-color territory with mixed regions neutral") {
    GoEnv black_corner({.komi = 0.5});
    play_line(black_corner, "A2 E5 B1 pass pass");
    check_score(black_corner, EndReason::TwoPasses, 1, 1.5);

    GoEnv white_corner({.komi = 0});
    play_line(white_corner, "E5 A2 pass B1 pass pass");
    check_score(white_corner, EndReason::TwoPasses, -1, -2.0);
}

TEST_CASE("the limiting play counts passes and two passes take precedence") {
    GoEnv limited({.max_moves = 3});
    play_line(limited, "A1 pass");
    CHECK_FALSE(limited.result());
    play_line(limited, "B1");
    CHECK(limited.move_count() == 3);
    CHECK(limited.to_play() == Player::White);
    check_score(limited, EndReason::MoveLimit, 1, 74.0);
    CHECK(limited.legal_actions().empty());

    GoEnv both({.max_moves = 2});
    play_line(both, "pass pass");
    check_score(both, EndReason::TwoPasses, -1, -7.0);
}

TEST_CASE("default move limit ends play on move 163") {
    GoEnv env;
    for (int ply = 0; ply < 163; ++ply) {
        CAPTURE(ply);
        REQUIRE_FALSE(env.result());
        const auto legal = env.legal_actions();
        REQUIRE_FALSE(legal.empty());
        REQUIRE(env.play(legal.front()));
    }
    REQUIRE(env.result().has_value());
    CHECK(env.result()->reason == EndReason::MoveLimit);
    CHECK(env.move_count() == 163);
    CHECK(env.legal_actions().empty());
}

TEST_CASE("resignation records the winner without adding a move") {
    for (Player resigning : {Player::Black, Player::White}) {
        GoEnv env;
        if (resigning == Player::White) {
            play_line(env, "E5");
        }
        const int moves = env.move_count();
        const Board before = env.board();
        REQUIRE(env.resign());
        REQUIRE(env.result().has_value());
        CHECK(env.result()->reason == EndReason::Resignation);
        CHECK(env.result()->black_result == (resigning == Player::Black ? -1 : 1));
        CHECK_FALSE(env.result()->black_margin);
        CHECK(env.result()->outcome_for(resigning) == -1);
        CHECK(env.move_count() == moves);
        CHECK(env.board() == before);
        CHECK(env.to_play() == resigning);
        CHECK(env.legal_actions().empty());
        CHECK_FALSE(env.resign());
        check_rejected(env, kPass);
    }
}

TEST_CASE("invalid rules fail during construction") {
    CHECK_THROWS_AS(GoEnv({.komi = std::numeric_limits<double>::infinity()}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.komi = std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.max_moves = 0}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.max_moves = -1}), std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
