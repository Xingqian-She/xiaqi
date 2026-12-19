#include "go_env/go_action.h"

#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <vector>

namespace xiaqi {

TEST_CASE("every point and pass round-trip in their own GTP coordinates") {
    REQUIRE(kBoardSides == std::array{9, 11, 13, 15, 17, 19});
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        CHECK(size.action_count() == n * n + 1);
        CHECK(size.parse_gtp_vertex("PaSs") == n * n);
        CHECK(size.format_gtp_vertex(n * n) == "pass");
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                CAPTURE(row, col);
                const auto action = size.action_id(row, col);
                REQUIRE(action == row * n + col);
                const auto vertex = size.format_gtp_vertex(*action);
                REQUIRE(vertex.has_value());
                CHECK(size.parse_gtp_vertex(*vertex) == action);
            }
        }
    }
    CHECK(kBoard9.format_gtp_vertex(0) == "A1");
    CHECK(kBoard9.format_gtp_vertex(7) == "H1");
    CHECK(kBoard9.format_gtp_vertex(8) == "J1");
    CHECK(kBoard9.format_gtp_vertex(9) == "A2");
    CHECK(kBoard9.format_gtp_vertex(40) == "E5");
    CHECK(kBoard9.parse_gtp_vertex("j9") == 80);
    CHECK(kBoard9.format_gtp_vertex(81) == "pass");
    CHECK(BoardSize{11}.format_gtp_vertex(81) == "E8");
    CHECK(BoardSize{13}.format_gtp_vertex(81) == "D7");
    CHECK(BoardSize{15}.format_gtp_vertex(81) == "G6");
    CHECK(BoardSize{17}.format_gtp_vertex(81) == "O5");
    CHECK(BoardSize{19}.format_gtp_vertex(81) == "F5");
    CHECK(BoardSize{13}.parse_gtp_vertex("n13") == 168);
    CHECK(BoardSize{13}.format_gtp_vertex(168) == "N13");
    CHECK(BoardSize{19}.parse_gtp_vertex("t19") == 360);
    CHECK(BoardSize{19}.format_gtp_vertex(360) == "T19");
}

TEST_CASE("unsupported sizes, malformed vertices and out-of-board actions are rejected") {
    for (int n : {-1, 0, 7, 8, 10, 12, 14, 16, 18, 20, 21}) {
        CHECK_THROWS_AS(BoardSize{n}, std::invalid_argument);
    }
    for (auto vertex : {"K1", "J10", "N13"}) CHECK_FALSE(kBoard9.parse_gtp_vertex(vertex));
    for (auto vertex : {"N14", "O1", "T19"}) CHECK_FALSE(BoardSize{13}.parse_gtp_vertex(vertex));
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        for (auto vertex : {"", "I1", "i9", "A0", "A", "1A", "A01", "A1x", " A1", "pass ",
                            "I10", "A010", "A+1", "A-2", "A20", "T20", "U1", "A99999999999"}) {
            CAPTURE(vertex);
            CHECK_FALSE(size.parse_gtp_vertex(vertex));
        }
        CHECK_FALSE(size.action_id(-1, 0));
        CHECK_FALSE(size.action_id(0, -1));
        CHECK_FALSE(size.action_id(n, 0));
        CHECK_FALSE(size.action_id(0, n));
        CHECK_FALSE(size.format_gtp_vertex(-1));
        CHECK_FALSE(size.format_gtp_vertex(n * n + 1));
        CHECK_THROWS_AS(size.neighbors(size.pass()), std::out_of_range);
        CHECK_THROWS_AS(size.neighbors(-1), std::out_of_range);
        CHECK_THROWS_AS(size.action_permutation(static_cast<BoardSymmetry>(8)), std::out_of_range);
    }
}

TEST_CASE("all eight symmetries map B3 in GTP orientation and fix tengen and pass") {
    // B3 到四边的距离不同。手算八个像，避免同一置换同时生成预期值和实测值。
    const auto check = [](BoardSize size, std::array<std::string_view, 8> expected) {
        for (std::size_t i = 0; i < kBoardSymmetries.size(); ++i) {
            CAPTURE(size.side(), i);
            const auto mapping = size.action_permutation(kBoardSymmetries[i]);
            REQUIRE(mapping.size() == size.action_count());
            CHECK(size.format_gtp_vertex(mapping[2 * size.side() + 1]) == expected[i]);
            std::vector<bool> seen(size.points());
            for (ActionId point = 0; point < size.points(); ++point) {
                const auto image = mapping[point];
                REQUIRE(image >= 0);
                REQUIRE(image < size.points());
                CHECK_FALSE(seen[image]);
                seen[image] = true;
            }
            const int tengen = size.points() / 2;
            CHECK(mapping[tengen] == tengen);
            CHECK(mapping[size.pass()] == size.pass());
        }
    };
    check(kBoard9, {"B3", "C8", "H7", "G2", "H3", "C2", "B7", "G8"});
    check(BoardSize{11}, {"B3", "C10", "K9", "J2", "K3", "C2", "B9", "J10"});
    check(BoardSize{13}, {"B3", "C12", "M11", "L2", "M3", "C2", "B11", "L12"});
    check(BoardSize{15}, {"B3", "C14", "O13", "N2", "O3", "C2", "B13", "N14"});
    check(BoardSize{17}, {"B3", "C16", "Q15", "P2", "Q3", "C2", "B15", "P16"});
    check(BoardSize{19}, {"B3", "C18", "S17", "R2", "S3", "C2", "B17", "R18"});
}

}  // namespace xiaqi
