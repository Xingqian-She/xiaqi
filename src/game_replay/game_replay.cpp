#include "game_replay/game_replay.h"

#include <utility>

namespace xiaqi {
namespace {

GoEnv initial_environment(const GameRecord& record) {
    if (record.game_id <= 0) {
        throw RecordError("game_id", "expected a positive database ID");
    }
    if (record.model_step < 0) {
        throw RecordError("model_step", "expected a nonnegative training step");
    }
    if (record.board_size != kBoardSize) {
        throw RecordError("board_size", "only 9x9 games are supported");
    }
    if (record.ko_rule != kPositionalKoRule) {
        throw RecordError("ko_rule", "expected positional superko");
    }
    try {
        return GoEnv(record.rules);
    } catch (const std::invalid_argument& error) {
        throw RecordError("rules", error.what());
    }
}

}  // namespace

ReplayedGame::ReplayedGame(GoEnv env, std::vector<RecordedMove> moves, std::vector<Player> to_play)
    : env_(std::move(env)), moves_(std::move(moves)), to_play_(std::move(to_play)) {}

ReplayedGame replay_game(const GameRecord& record) {
    auto env = initial_environment(record);
    auto moves = parse_record_text(record.record_text);
    std::vector<Player> to_play{env.to_play()};
    for (const auto& move : moves) {
        const auto line = to_play.size();
        if (env.result()) {
            throw RecordError("record_text", "move follows the end of the game", line);
        }
        for (auto visit : move.visits) {
            if (!env.is_legal(visit.action)) {
                throw RecordError("record_text", "illegal root candidate " + std::to_string(visit.action), line);
            }
        }
        if (!env.play(move.action)) {
            throw RecordError("record_text", "illegal played action " + std::to_string(move.action), line);
        }
        to_play.push_back(env.to_play());
    }

    if (env.move_count() != record.move_count) {
        throw RecordError("move_count", "replayed " + std::to_string(env.move_count()) + " moves");
    }
    if (record.end_reason == EndReason::Resignation && !env.resign()) {
        throw RecordError("end_reason", "resignation follows a rule terminal");
    }
    const auto result = env.result();
    if (!result || result->reason != record.end_reason) {
        throw RecordError("end_reason", "replay did not reach the declared ending");
    }
    if (result->black_result != record.black_result) {
        throw RecordError("black_result", "replayed black result is " + std::to_string(result->black_result));
    }
    return ReplayedGame(std::move(env), std::move(moves), std::move(to_play));
}

}  // namespace xiaqi
