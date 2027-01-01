#include "go_env/go_env.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace xiaqi {
namespace {

ActionId vertex(BoardSize size, std::string_view text) {
    const auto action = size.parse_gtp_vertex(text);
    REQUIRE(action.has_value());
    return *action;
}

void play_line(GoEnv& env, std::string_view line) {
    std::istringstream input{std::string(line)};
    for (std::string token; input >> token;) {
        CAPTURE(token, env.move_count());
        REQUIRE(env.play(vertex(env.board_size(), token)));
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

TEST_CASE("black starts on the full board with all points and pass legal") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        GoEnv env({size});
        REQUIRE(env.board_history().size() == 1);
        CHECK(env.board() == Board(n * n));
        CHECK(env.to_play() == Player::Black);
        CHECK(env.move_count() == 0);
        CHECK_FALSE(env.result());
        const auto legal = env.legal_actions();
        REQUIRE(legal.size() == n * n + 1);
        for (ActionId action = 0; action <= n * n; ++action) {
            CHECK(legal[action] == action);
            CHECK(env.is_legal(action));
        }
        check_rejected(env, -1);
        check_rejected(env, n * n + 1);
    }
}

TEST_CASE("interleaved games use their own action 81, neighbors and pass") {
    GoEnv small({kBoard9}), middle({BoardSize{13}}), large({BoardSize{19}});
    for (auto* game : {&small, &middle, &large}) REQUIRE(game->play(81));
    CHECK(small.board() == Board(81));
    CHECK(middle.board()[vertex(middle.board_size(), "D7")] == Player::Black);
    CHECK(large.board()[vertex(large.board_size(), "F5")] == Player::Black);
    REQUIRE(large.play(169));
    CHECK(large.board()[169] == Player::White);
    REQUIRE(middle.play(169));
    REQUIRE(small.play(81));
    check_score(small, EndReason::TwoPasses, -1, -7);
    CHECK_FALSE(large.result());
    CHECK_FALSE(middle.result());
    REQUIRE(middle.play(169));
    check_score(middle, EndReason::TwoPasses, 1, 162);
    play_line(large, "pass pass");
    check_score(large, EndReason::TwoPasses, -1, -7);
}

TEST_CASE("occupied points and multi-stone suicide leave the position intact") {
    GoEnv env({kBoard9});
    play_line(env, "A1 A2 J9 C1 J8 B2");
    check_rejected(env, vertex(kBoard9, "A1"));
    check_rejected(env, vertex(kBoard9, "B1"));
    CHECK(env.board()[vertex(kBoard9, "A1")] == Player::Black);
    CHECK_FALSE(env.result());
}

TEST_CASE("one play captures two enemy groups and gains its only liberties") {
    GoEnv env({kBoard9});
    play_line(env, "C1 B1 A3 A2 B2 J9");
    REQUIRE(env.is_legal(vertex(kBoard9, "A1")));
    play_line(env, "A1");
    CHECK(env.board()[vertex(kBoard9, "A1")] == Player::Black);
    CHECK_FALSE(env.board()[vertex(kBoard9, "B1")]);
    CHECK_FALSE(env.board()[vertex(kBoard9, "A2")]);
    CHECK(env.board()[vertex(kBoard9, "J9")] == Player::White);
    CHECK(env.to_play() == Player::White);
}

TEST_CASE("a corner move is suicide until it captures the chain touching it on two sides") {
    GoEnv env({kBoard9});
    const ActionId corner = vertex(kBoard9, "A1");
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
        const ActionId point = vertex(kBoard9, captured);
        CHECK(before_capture[point] == Player::White);
        CHECK_FALSE(env.board()[point]);
    }
    CHECK(env.move_count() == 9);
}

TEST_CASE("capture removes the whole connected chain") {
    GoEnv env({kBoard9});
    play_line(env, "A2 A1 J9 B1 B2 H9 C1");
    CHECK_FALSE(env.board()[vertex(kBoard9, "A1")]);
    CHECK_FALSE(env.board()[vertex(kBoard9, "B1")]);
    CHECK(env.board()[vertex(kBoard9, "C1")] == Player::Black);
}

TEST_CASE("ko blocks immediate recapture and allows recapture after a threat and reply") {
    GoEnv env({kBoard9});
    play_line(env, "A2 A1 pass C1 pass B2 B1");
    CHECK_FALSE(env.board()[vertex(kBoard9, "A1")]);
    check_rejected(env, vertex(kBoard9, "A1"));
    play_line(env, "J9 H9 A1");
    CHECK(env.board()[vertex(kBoard9, "A1")] == Player::White);
    CHECK_FALSE(env.board()[vertex(kBoard9, "B1")]);
}

TEST_CASE("positional superko finds a three-ko cycle beyond eight frames with opposite turn") {
    // 三个劫分别靠左下、右下、左上角。把同一棋形移到各自的真实边线。
    const auto check = [](BoardSize size, std::string_view setup, std::string_view cycle,
                          std::string_view recapture, std::string_view removed) {
        CAPTURE(size.side());
        GoEnv env({size});
        play_line(env, setup);
        REQUIRE(env.move_count() == 14);
        REQUIRE(env.to_play() == Player::Black);
        const Board at_ply_14 = env.board();
        play_line(env, cycle);
        REQUIRE(env.move_count() == 22);
        REQUIRE(env.to_play() == Player::Black);
        Board after_recapture = env.board();
        after_recapture[vertex(size, recapture)] = Player::Black;
        after_recapture[vertex(size, removed)].reset();
        REQUIRE(after_recapture == at_ply_14);
        // 黑回提后应轮白，与第 14 手后的执子方相反。位置超级劫只比较棋子。
        const auto recent = env.board_history().last(8);
        REQUIRE(std::ranges::find(recent, at_ply_14) == recent.end());
        check_rejected(env, vertex(size, recapture));
    };
    check(kBoard9, "A2 A1 J2 J1 A9 A8 C9 C1 B8 B2 pass G1 pass H2",
          "B1 pass H1 B9 pass A1 pass J1", "A9", "B9");
    check(BoardSize{11}, "A2 A1 L2 L1 A11 A10 C11 C1 B10 B2 pass J1 pass K2",
          "B1 pass K1 B11 pass A1 pass L1", "A11", "B11");
    check(BoardSize{13}, "A2 A1 N2 N1 A13 A12 C13 C1 B12 B2 pass L1 pass M2",
          "B1 pass M1 B13 pass A1 pass N1", "A13", "B13");
    check(BoardSize{15}, "A2 A1 P2 P1 A15 A14 C15 C1 B14 B2 pass N1 pass O2",
          "B1 pass O1 B15 pass A1 pass P1", "A15", "B15");
    check(BoardSize{17}, "A2 A1 R2 R1 A17 A16 C17 C1 B16 B2 pass P1 pass Q2",
          "B1 pass Q1 B17 pass A1 pass R1", "A17", "B17");
    check(BoardSize{19}, "A2 A1 T2 T1 A19 A18 C19 C1 B18 B2 pass R1 pass S2",
          "B1 pass S1 B19 pass A1 pass T1", "A19", "B19");
}

TEST_CASE("fast enumeration agrees with independent trials through capture, pass and long histories") {
    for (auto side : kBoardSides) {
        CAPTURE(side);
        BoardSize size{side};
        GoRules rules{.board_size=size,.komi=6.5};
        std::mt19937 rng(100 + side);
        GoEnv reference(rules), fast(rules,BoardImpl::Fast);
        LegalStats calls;
        auto legal = fast.legal_actions(&calls);
        REQUIRE(calls.shortcuts == size.points());
        while (!reference.result()) {
            CAPTURE(reference.move_count());
            const auto expected = reference.legal_actions();
            REQUIRE(legal == expected);
            REQUIRE(std::ranges::equal(fast.board_history(),reference.board_history()));
            REQUIRE(fast.to_play() == reference.to_play());
            REQUIRE_FALSE(fast.result());
            const auto move = expected.size() == 1 || reference.move_count()%37 == 12
                ? size.pass() : expected[rng()%(expected.size()-1)];
            REQUIRE(reference.play(move));
            REQUIRE(fast.play(move));
            legal = fast.legal_actions(&calls);
        }
        REQUIRE(fast.result());
        CHECK(legal.empty());
        CHECK(calls.reference == 0);
        CHECK(calls.fast == reference.move_count());
        CHECK(calls.shortcuts < calls.empty_points);
        CHECK(std::ranges::equal(fast.board_history(),reference.board_history()));
        CHECK(fast.to_play() == reference.to_play());
        CHECK(fast.result()->reason == reference.result()->reason);
        CHECK(fast.result()->black_margin == reference.result()->black_margin);
        CHECK(fast.result()->black_result == reference.result()->black_result);
    }
}

TEST_CASE("a captured point with empty neighbours is still checked against the entire history") {
    GoEnv game({kBoard9},BoardImpl::Fast);
    // 白 A2 提黑 A1，白再占 A1。黑 A3 提掉三颗白子，A1 和两侧都重新空出。
    play_line(game,"A1 B1 C1 A2 B2 A1 A3 pass");
    LegalStats calls;
    const auto legal = game.legal_actions(&calls);
    CHECK(legal.front() == vertex(kBoard9,"A1"));
    CHECK(calls.empty_points == 78);
    CHECK(calls.shortcuts == 77);
}

TEST_CASE("fast enumeration rejects suicide, immediate ko, occupied points and finished games") {
    GoEnv env({kBoard9},BoardImpl::Fast);
    play_line(env,"A2 A1 pass C1 pass B2 B1");
    check_rejected(env,vertex(kBoard9,"A1"));
    check_rejected(env,vertex(kBoard9,"B1"));
    check_rejected(env,kBoard9.pass()+1);
    play_line(env,"J9 H9 A1");
    check_rejected(env,vertex(kBoard9,"B1"));
    CHECK(env.resign());
    CHECK(env.legal_actions().empty());
    CHECK_FALSE(env.result()->black_margin.has_value());
    GoEnv suicide({kBoard9},BoardImpl::Fast);
    play_line(suicide,"A2 J9 B1");
    check_rejected(suicide,vertex(kBoard9,"A1"));
    GoEnv limit({.board_size=kBoard9,.max_moves=2},BoardImpl::Fast);
    play_line(limit,"pass pass");
    check_score(limit,EndReason::TwoPasses,-1,-7);
}

TEST_CASE("two passes on an empty board award only komi and close the game") {
    GoEnv env({kBoard9});
    REQUIRE(env.play(kBoard9.pass()));
    CHECK(env.to_play() == Player::White);
    CHECK_FALSE(env.result());
    check_rejected(env, -1);
    REQUIRE(env.is_legal(kBoard9.pass()));
    REQUIRE(env.play(kBoard9.pass()));
    REQUIRE(env.board_history().size() == 3);
    CHECK(env.move_count() == 2);
    CHECK(env.to_play() == Player::Black);
    CHECK(std::ranges::all_of(env.board_history(), [](const Board& board) { return board == Board(kBoard9.points()); }));
    check_score(env, EndReason::TwoPasses, -1, -7.0);
    CHECK(env.legal_actions().empty());
    check_rejected(env, kBoard9.pass());
    check_rejected(env, vertex(kBoard9, "E5"));
    CHECK_FALSE(env.resign());
    check_score(env, EndReason::TwoPasses, -1, -7.0);

    GoEnv even({.board_size = kBoard9, .komi = 0});
    play_line(even, "pass pass");
    check_score(even, EndReason::TwoPasses, 0, 0.0);
}

TEST_CASE("area scoring counts stones and single-color territory with mixed regions neutral") {
    GoEnv black_corner({.board_size = kBoard9, .komi = 0.5});
    play_line(black_corner, "A2 E5 B1 pass pass");
    check_score(black_corner, EndReason::TwoPasses, 1, 1.5);

    GoEnv white_corner({.board_size = kBoard9, .komi = 0});
    play_line(white_corner, "E5 A2 pass B1 pass pass");
    check_score(white_corner, EndReason::TwoPasses, -1, -2.0);
}

TEST_CASE("the limiting play counts passes and two passes take precedence") {
    GoEnv limited({.board_size = kBoard9, .max_moves = 3});
    play_line(limited, "A1 pass");
    CHECK_FALSE(limited.result());
    play_line(limited, "B1");
    CHECK(limited.move_count() == 3);
    CHECK(limited.to_play() == Player::White);
    check_score(limited, EndReason::MoveLimit, 1, 74.0);
    CHECK(limited.legal_actions().empty());

    GoEnv both({.board_size = kBoard9, .max_moves = 2});
    play_line(both, "pass pass");
    check_score(both, EndReason::TwoPasses, -1, -7.0);
}

TEST_CASE("move limits default at construction and explicit limits take precedence") {
    for (auto [n, limit] : {std::pair{9, 163}, std::pair{11, 243}, std::pair{13, 339},
                            std::pair{15, 451}, std::pair{17, 579}, std::pair{19, 723}}) {
        CAPTURE(n);
        const BoardSize size{n};
        GoEnv env({size});
        REQUIRE(env.rules().max_moves == limit);
        CHECK(GoEnv({.board_size = size, .komi = 0.5}).rules().max_moves == limit);
        CHECK(GoEnv({.board_size = size, .max_moves = 163}).rules().max_moves == 163);
        for (int ply = 0; ply < limit; ++ply) {
            CAPTURE(ply);
            REQUIRE_FALSE(env.result());
            ActionId action = 0;
            while (action < size.pass() && !env.is_legal(action)) ++action;
            REQUIRE(env.play(action));
        }
        REQUIRE(env.result().has_value());
        CHECK(env.result()->reason == EndReason::MoveLimit);
        CHECK(env.move_count() == limit);
        CHECK(env.legal_actions().empty());
        GoEnv both({.board_size = size, .max_moves = 2});
        play_line(both, "pass pass");
        check_score(both, EndReason::TwoPasses, -1, -7);
    }
}

TEST_CASE("resignation records the winner without adding a move") {
    for (Player resigning : {Player::Black, Player::White}) {
        GoEnv env({kBoard9});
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
        check_rejected(env, kBoard9.pass());
    }
}

TEST_CASE("invalid rules fail during construction") {
    CHECK_THROWS_AS(GoEnv({.board_size = kBoard9, .komi = std::numeric_limits<double>::infinity()}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.board_size = kBoard9, .komi = std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.board_size = kBoard9, .max_moves = 0}), std::invalid_argument);
    CHECK_THROWS_AS(GoEnv({.board_size = kBoard9, .max_moves = -1}), std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
