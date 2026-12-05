#include "go_env/go_action.h"

#include <catch2/catch_test_macros.hpp>

namespace xiaqi {

TEST_CASE("all 82 actions round-trip through GTP") {
    for (int row = 0; row < kBoardSize; ++row) {
        for (int col = 0; col < kBoardSize; ++col) {
            CAPTURE(row, col);
            const auto action = action_id(row, col);
            REQUIRE(action == row * 9 + col);
            const auto vertex = format_gtp_vertex(*action);
            REQUIRE(vertex.has_value());
            CHECK(parse_gtp_vertex(*vertex) == action);
        }
    }
    CHECK(format_gtp_vertex(0) == "A1");
    CHECK(format_gtp_vertex(7) == "H1");
    CHECK(format_gtp_vertex(8) == "J1");
    CHECK(format_gtp_vertex(9) == "A2");
    CHECK(format_gtp_vertex(40) == "E5");
    CHECK(format_gtp_vertex(80) == "J9");
    CHECK(format_gtp_vertex(81) == "pass");
    CHECK(parse_gtp_vertex("pass") == 81);
    CHECK(parse_gtp_vertex("PaSs") == kPass);
    CHECK(parse_gtp_vertex("j9") == 80);
}

TEST_CASE("invalid coordinates and action IDs are rejected") {
    for (auto vertex : {"", "I1", "i9", "K1", "A0", "J10", "A", "1A", "A01", "A1x", " A1", "pass "}) {
        CAPTURE(vertex);
        CHECK_FALSE(parse_gtp_vertex(vertex).has_value());
    }
    CHECK_FALSE(action_id(-1, 0));
    CHECK_FALSE(action_id(0, -1));
    CHECK_FALSE(action_id(9, 0));
    CHECK_FALSE(action_id(0, 9));
    CHECK_FALSE(format_gtp_vertex(-1));
    CHECK_FALSE(format_gtp_vertex(82));
}

}  // namespace xiaqi
