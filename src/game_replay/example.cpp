#include "game_replay/game_replay.h"
#include <iostream>

int main() {
    const xiaqi::GameRecord record{
        .game_id = 7, .rules = {.board_size = xiaqi::BoardSize{19}, .komi = 0, .max_moves = 2},
        .move_count = 2, .black_result = 0, .end_reason = xiaqi::EndReason::MoveLimit,
        .record_text = "81 81:70 361:30\n360"};
    const auto game = xiaqi::replay_game(record);
    std::cout << game.moves().size() << ' ' << game.board_history().size() << ' '
              << game.result().black_result << '\n';
}
