#include "engine/game_json.h"
#include "game_replay/game_replay.h"
#include <iostream>

namespace xiaqi::engine {
namespace {

Json frames(const GameRecord& record) {
    const auto game = replay_game(record);
    Json boards = Json::array(), players = Json::array(), moves = Json::array();
    const auto size = game.board_size();
    for (const auto& board : game.board_history()) {
        std::string cells;
        for (auto stone : board) cells += !stone ? '.' : *stone == Player::Black ? 'B' : 'W';
        boards.push_back(cells);
    }
    for (auto player : game.to_play_history()) players.push_back(player == Player::Black ? "B" : "W");
    for (const auto& move : game.moves()) {
        int64_t total = 0, selected = 0;
        for (auto visit : move.visits) {
            total += visit.count;
            if (visit.action == move.action) selected = visit.count;
        }
        moves.push_back({{"id",move.action},{"vertex",size.format_gtp_vertex(move.action).value()},
                         {"total",total},{"selected",selected}});
    }
    const auto result = game.result();
    return {{"game_id",record.game_id},{"board_size",size.side()},{"columns",size.columns()},
            {"boards",std::move(boards)},{"players",std::move(players)},{"moves",std::move(moves)},
            {"black_result",result.black_result},{"end_reason",end_reason_name(result.reason)},
            {"black_margin",result.black_margin ? Json(*result.black_margin) : Json(nullptr)}};
}

}  // namespace
}  // namespace xiaqi::engine

// 一次读入一批已提交的行。整批成功才交付，错误写 stderr，退出码非零。
int main() {
    using namespace xiaqi::engine;
    try {
        const auto rows = Json::parse(std::cin);
        if (!rows.is_array()) throw std::invalid_argument("expected a games array");
        auto results = Json::array();
        for (const auto& row : rows) results.push_back(frames(game_from_row(row)));
        std::cout << results.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
