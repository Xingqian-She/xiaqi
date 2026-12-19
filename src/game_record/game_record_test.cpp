#include "game_record/game_record.h"

#include <catch2/catch_test_macros.hpp>

#include <limits>

namespace xiaqi {

TEST_CASE("played moves and visits use the full action range of their board") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        const int pass = n * n;
        const std::vector<RecordedMove> moves{{81, {{pass, 1}, {pass - 1, 2}}}, {pass, {{0, 9}}}};
        const auto text = serialize_record_text(size, moves);
        CHECK(parse_record_text(size, text) == moves);
        CHECK(text == "81 " + std::to_string(pass) + ":1 " + std::to_string(pass - 1) +
                      ":2\n" + std::to_string(pass) + " 0:9");
        for (const RecordedMove& bad : std::vector<RecordedMove>{
                 {pass + 1, {}}, {0, {{pass + 1, 1}}}, {0, {{pass, 1}, {pass, 2}}}}) {
            const std::array lines{moves.front(), bad};
            CHECK_THROWS_AS(serialize_record_text(size, lines), RecordError);
        }
        const auto outside = std::to_string(pass + 1);
        CHECK_THROWS_AS(parse_record_text(size, outside), RecordError);
        CHECK_THROWS_AS(parse_record_text(size, "0 " + outside + ":1"), RecordError);
    }
}

TEST_CASE("sparse raw visits and bare moves round-trip with LF and CRLF") {
    const std::vector<RecordedMove> moves{
        {40, {{40, 70}, {31, 30}}}, {41, {{41, 60}, {22, 40}}},
        {81, {{81, 90}, {31, 10}}}, {81, {}}};
    const auto canonical = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81";
    CHECK(serialize_record_text(kBoard9, moves) == canonical);
    CHECK(parse_record_text(kBoard9, canonical) == moves);
    CHECK(parse_record_text(kBoard9, "40 40:70 31:30\r\n41 41:60 22:40\r\n81 81:90 31:10\r\n81\r\n") == moves);
    CHECK(parse_record_text(kBoard9, std::string(canonical) + "\n") == moves);
    CHECK(parse_record_text(kBoard9, "").empty());
    CHECK(serialize_record_text(kBoard9, {}).empty());
    CHECK(parse_record_text(kBoard9, " 0\t81:4294967295  ").at(0).visits.at(0).count ==
          std::numeric_limits<std::uint32_t>::max());
}

TEST_CASE("malformed tokens and blank moves identify their physical line") {
    for (auto bad : {"82", "-1", "+1", "1x", "1 82:1", "1 3:0", "1 3:-1", "1 1:1 1:2",
                     "1 1:4294967296", "1 1:2.5", "1 1:2:3", "1 1", "1 :2", "1 2:", " ",
                     "0\r81", "\n81"}) {
        CAPTURE(bad);
        try {
            parse_record_text(kBoard9, std::string("40\n") + bad);
            FAIL("invalid record accepted");
        } catch (const RecordError& error) {
            CHECK(error.field == "record_text");
            CHECK(error.line == 2);
            CHECK(std::string_view(error.what()).find("line 2") != std::string_view::npos);
        }
    }
}

TEST_CASE("serialization checks the same action and sparse visit constraints") {
    for (const RecordedMove& bad : std::vector<RecordedMove>{
             {-1, {}}, {82, {}}, {0, {{-1, 1}}}, {0, {{82, 1}}}, {0, {{1, 0}}}, {0, {{1, 1}, {1, 2}}}}) {
        const std::vector<RecordedMove> moves{{40, {}}, bad};
        try {
            serialize_record_text(kBoard9, moves);
            FAIL("invalid move serialized");
        } catch (const RecordError& error) {
            CHECK(error.line == 2);
        }
    }
}

}  // namespace xiaqi
