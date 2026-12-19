#include "engine/game_json.h"

namespace xiaqi::engine {
namespace {

constexpr std::pair<EndReason, std::string_view> endings[]{
    {EndReason::TwoPasses, "two_passes"},
    {EndReason::MoveLimit, "move_limit"},
    {EndReason::Resignation, "resignation"}
};

EndReason read_ending(std::string_view value) {
    for (auto [reason, name] : endings) {
        if (value == name) return reason;
    }
    throw FieldError("end_reason", "unknown ending: " + std::string(value));
}

}  // namespace

BoardSize read_board_size(const Json& row) {
    const auto side = field<int>(row, "board_size");
    try {
        return BoardSize{side};
    } catch (const std::invalid_argument& e) {
        throw FieldError("board_size", e.what());
    }
}

std::string_view end_reason_name(EndReason reason) {
    for (auto [ending, name] : endings) {
        if (reason == ending) return name;
    }
    throw FieldError("end_reason", "unknown ending");
}

GameRecord game_from_row(const Json& row) {
    GameRecord r{.rules = {read_board_size(row)}};
    r.game_id = field<GameId>(row, "game_id");
    r.model_step = field<int64_t>(row, "model_step");
    r.rules.komi = field<double>(row, "komi");
    r.ko_rule = field<std::string>(row, "ko_rule");
    r.rules.max_moves = field<int>(row, "max_moves");
    r.move_count = field<int>(row, "move_count");
    r.black_result = field<int>(row, "black_result");
    r.end_reason = read_ending(field<std::string>(row, "end_reason"));
    r.record_text = field<std::string>(row, "record_text");
    return r;
}

}  // namespace xiaqi::engine
