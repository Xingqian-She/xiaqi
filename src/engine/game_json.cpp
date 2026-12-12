#include "engine/game_json.h"

namespace xiaqi::engine {

GameRecord game_from_row(const Json& row) {
    GameRecord r;
    r.game_id = field<GameId>(row, "game_id");
    r.model_step = field<int64_t>(row, "model_step");
    r.board_size = field<int>(row, "board_size");
    r.rules.komi = field<double>(row, "komi");
    r.ko_rule = field<std::string>(row, "ko_rule");
    r.rules.max_moves = field<int>(row, "max_moves");
    r.move_count = field<int>(row, "move_count");
    r.black_result = field<int>(row, "black_result");
    auto ending = field<std::string>(row, "end_reason");
    if (ending == "two_passes") r.end_reason = EndReason::TwoPasses;
    else if (ending == "move_limit") r.end_reason = EndReason::MoveLimit;
    else if (ending == "resignation") r.end_reason = EndReason::Resignation;
    else throw FieldError("end_reason", "unknown ending: " + ending);
    r.record_text = field<std::string>(row, "record_text");
    return r;
}

}  // namespace xiaqi::engine
