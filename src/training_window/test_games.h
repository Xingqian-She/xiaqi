#pragma once

#include "game_record/game_record.h"

namespace xiaqi::test_games {

inline GameRecord four_moves() {
    return {.game_id = 1, .rules = {kBoard9}, .move_count = 4, .black_result = -1,
            .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"};
}

inline GameRecord truncated_passes() {
    return {.game_id = 3, .rules = {kBoard9}, .move_count = 2, .black_result = -1,
            .record_text = "81 81:4294967295 0:4294967295\n81 0:2"};
}

inline GameRecord eight_views() {
    return {.game_id = 8, .rules = {kBoard9}, .move_count = 12, .black_result = -1,
            .record_text = "10\n31\n12\n53\n20\n60\n23\n42\n0 0:300 81:100\n2 2:100\n81 81:3 11:1\n81"};
}

}  // namespace xiaqi::test_games
