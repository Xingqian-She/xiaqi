#include "game_replay/game_replay.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <limits>

namespace xiaqi {
namespace {

void check_rejected(const GameRecord& record, std::string_view field,
                    std::optional<std::size_t> line = std::nullopt) {
    CAPTURE(field, record.record_text);
    try {
        replay_game(record);
        FAIL("invalid game accepted");
    } catch (const RecordError& error) {
        CHECK(error.field == field);
        CHECK(error.line == line);
    }
}

TEST_CASE("replay owns the pre-move history, turns and original counts") {
    const auto game = replay_game({.game_id = 1, .move_count = 4, .black_result = -1,
                                   .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"});
    REQUIRE(game.moves().size() == 4);
    CHECK(game.moves()[0].visits == std::vector<RootVisit>{{40, 70}, {31, 30}});
    CHECK(game.moves()[3].visits.empty());
    const auto history = game.board_history();
    REQUIRE(history.size() == 5);
    CHECK(history[0] == Board{});
    CHECK(history[1][40] == Player::Black);
    CHECK_FALSE(history[1][41]);
    CHECK(history[2][41] == Player::White);
    CHECK(history[3] == history[2]);
    CHECK(history[4] == history[3]);
    const std::array turns{Player::Black, Player::White, Player::Black, Player::White, Player::Black};
    CHECK(std::ranges::equal(game.to_play_history(), turns));
    CHECK(game.result().reason == EndReason::TwoPasses);
    CHECK(game.result().black_margin == -7.0);
}

TEST_CASE("per-game move limit and komi control the terminal result") {
    GameRecord record{.game_id = 1, .rules = {.komi = 0, .max_moves = 2},
                      .move_count = 2, .black_result = 0, .end_reason = EndReason::MoveLimit,
                      .record_text = "40\n41"};
    CHECK(replay_game(record).result().reason == EndReason::MoveLimit);
    record.rules.max_moves = 3;
    check_rejected(record, "end_reason");
    record.record_text = "81\n81";
    record.rules.max_moves = 2;
    check_rejected(record, "end_reason");
    record.end_reason = EndReason::TwoPasses;
    CHECK(replay_game(record).result().black_result == 0);
    record.rules.komi = 0.5;
    check_rejected(record, "black_result");
}

TEST_CASE("resignation keeps the final turn and adds no move") {
    GameRecord record{.game_id = 1, .black_result = -1, .end_reason = EndReason::Resignation};
    const auto empty = replay_game(record);
    CHECK(empty.moves().empty());
    REQUIRE(empty.board_history().size() == 1);
    CHECK(empty.to_play_history().back() == Player::Black);
    record.record_text = "40";
    record.move_count = 1;
    check_rejected(record, "black_result");
    record.black_result = 1;
    const auto one = replay_game(record);
    CHECK(one.moves().size() == 1);
    CHECK(one.board_history().size() == 2);
    CHECK(one.to_play_history().back() == Player::White);
    CHECK_FALSE(one.result().black_margin);
}

TEST_CASE("illegal candidates and played moves are checked in the preceding position") {
    GameRecord record{.game_id = 1, .move_count = 2, .black_result = -1};
    record.record_text = "40\n41 40:10";
    check_rejected(record, "record_text", 2);
    record.record_text = "40\n40";
    check_rejected(record, "record_text", 2);
    // A2 A1 pass C1 pass B2 B1，白在 A1 立即回提违反位置超级劫。
    record.record_text = "9\n0\n81\n2\n81\n10\n1\n81 0:1";
    check_rejected(record, "record_text", 8);
    record.record_text = "81\n81\n0";
    check_rejected(record, "record_text", 3);
}

TEST_CASE("incomplete games and conflicting metadata identify the field") {
    GameRecord record{.game_id = 1, .move_count = 1, .black_result = -1, .record_text = "81"};
    check_rejected(record, "end_reason");
    record.record_text += "\n81";
    check_rejected(record, "move_count");
    record.move_count = 2;
    record.end_reason = EndReason::Resignation;
    check_rejected(record, "end_reason");
    record.end_reason = EndReason::TwoPasses;
    record.black_result = 2;
    check_rejected(record, "black_result");
}

TEST_CASE("replay validates the committed row and supported rules") {
    GameRecord record{.game_id = 1, .black_result = -1, .end_reason = EndReason::Resignation};
    SECTION("database ID") {
        record.game_id = 0;
        check_rejected(record, "game_id");
    }
    SECTION("model step") {
        record.model_step = -1;
        check_rejected(record, "model_step");
    }
    SECTION("board size") {
        record.board_size = 19;
        check_rejected(record, "board_size");
    }
    SECTION("ko rule") {
        record.ko_rule = "situational";
        check_rejected(record, "ko_rule");
    }
    SECTION("komi") {
        record.rules.komi = std::numeric_limits<double>::infinity();
        check_rejected(record, "rules");
    }
    SECTION("move limit") {
        record.rules.max_moves = 0;
        check_rejected(record, "rules");
    }
}

}  // namespace
}  // namespace xiaqi
