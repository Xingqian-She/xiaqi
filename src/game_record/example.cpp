#include "game_record/game_record.h"
#include <iostream>

int main() {
    const xiaqi::BoardSize size{13};
    const auto moves = xiaqi::parse_record_text(size, "81 81:3 169:1\r\n169\r\n");
    std::cout << xiaqi::serialize_record_text(size, moves) << '\n';
}
