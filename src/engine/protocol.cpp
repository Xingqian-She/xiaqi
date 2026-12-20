#include "engine/protocol.h"

namespace xiaqi::engine {
namespace {

Json loss_fields(LossMean value) { return {{"count", value.count}, {"mean", value.mean}}; }

Json head_fields(const std::array<HeadMetrics, HeadCount>& metrics) {
    Json heads = Json::object();
    for (size_t i = 0; i < metrics.size(); ++i) {
        auto depths = Json::array();
        for (auto value : metrics[i].by_depth) depths.push_back(loss_fields(value));
        heads[kLossNames[i]] = {{"weight", kLossWeights[i]}, {"full", loss_fields(metrics[i].full)},
                                {"by_depth", std::move(depths)}};
    }
    return heads;
}

Json review_fields(const GameReview& review) {
    Json turns = Json::array(), hits = Json::array();
    for (const auto& turn : review.turns) {
        Json action = nullptr;
        if (turn.action) {
            const auto& a = *turn.action;
            const auto& edge = a.selected.edge;
            action = {{"id",edge.action},{"p",edge.prior},{"p_model",a.model_prior},{"p_logit",a.logit},
                      {"p_noise",a.noise ? Json(*a.noise) : Json(nullptr)},{"v",a.selected.child_value},
                      {"terminal",a.selected.terminal},{"mean",edge.mean_value},{"count",edge.visits}};
        }
        turns.push_back({{"time_ms",turn.time_ms},{"action",std::move(action)},
                         {"root",{{"v",turn.root_value},{"mean",turn.search_value},{"count",turn.visits}}}});
    }
    if (review.trials) {
        for (size_t i = 0; i < kTrialThresholds.size(); ++i) {
            auto hit = review.trials->hits[i];
            if (hit.turn) hits.push_back({{"threshold",kTrialThresholds[i]},{"turn",hit.turn},
                                          {"player",hit.player == Player::Black ? "B" : "W"}});
        }
    }
    return {{"index",review.index},{"turns",std::move(turns)},{"hits",std::move(hits)},{"exempt",review.exempt}};
}

}  // namespace

Json pool_fields(ReplayBufferStatus s) {
    return {{"game_count", s.game_count}, {"window_count", s.window_count}, {"ready", s.ready}};
}

Json metric_fields(const TrainMetrics& metrics) {
    auto batches = Json::array();
    for (const auto& batch : metrics.batches) {
        Json item{{"board_size", batch.board_size.side()}, {"batch_size", batch.batch_size},
                  {"mini_batch_size", batch.mini_batch_size}, {"unroll", batch.heads[Policy].by_depth.size() - 1},
                  {"total_loss", batch.total_loss}, {"heads", head_fields(batch.heads)}};
        if (batch.min_policy_visits) item["min_policy_visits"] = *batch.min_policy_visits;
        batches.push_back(std::move(item));
    }
    Json result{{"model_step", metrics.model_step}, {"learning_rate", metrics.learning_rate}, {"total_loss", metrics.total_loss},
                {"heads", head_fields(metrics.heads)}, {"batches", std::move(batches)},
                {"gradient_norm", metrics.gradient_norm}, {"clipped", metrics.clipped}};
    if (metrics.peak_allocated_bytes) {
        result["peak_allocated_bytes"] = *metrics.peak_allocated_bytes;
        result["peak_reserved_bytes"] = *metrics.peak_reserved_bytes;
    }
    return result;
}

Json finished_fields(const FinishedGame& finished) {
    const auto& g = finished.record;
    Json event{{"event","game_finished"},{"local_game_id","g"+std::to_string(finished.local_id)},
            {"fast_moves",finished.fast_moves},{"slow_moves",finished.slow_moves},
            {"game",{{"board_size",g.rules.board_size.side()},{"komi",g.rules.komi},{"max_moves",g.rules.max_moves},
                     {"model_step",g.model_step},{"ko_rule",g.ko_rule},{"black_result",g.black_result},
                     {"end_reason",end_reason_name(g.end_reason)},
                     {"move_count",g.move_count},{"record_text",g.record_text}}}};
    if (!finished.encoder_trace.empty()) event["encoder_trace"] = finished.encoder_trace;
    if (finished.review) event["review"] = review_fields(*finished.review);
    return event;
}

Json trial_fields(const TrialReport& report, const ResignOptions& options) {
    auto group = [](const TrialGroup& source) -> Json {
        auto rows = Json::array();
        for (size_t i = 0; i < source.counts.size(); ++i) {
            const auto& c = source.counts[i];
            rows.push_back({{"threshold",kTrialThresholds[i]},{"wins",c.wins},{"draws",c.draws},
                            {"losses",c.losses},{"turn_sum",c.turn_sum},{"saved_moves",c.saved_moves}});
        }
        return {{"games",source.games},{"rows",std::move(rows)}};
    };
    return {{"turns",options.turns},{"enabled",options.enabled},{"threshold",options.threshold},
            {"natural",group(report.natural)},{"exempt",group(report.exempt)}};
}

Json import_games(ReplayPools& pools, const Json& games, std::optional<BoardSize> expected) {
    if (expected) pools.at(*expected);
    if (!games.is_array()) throw std::invalid_argument("games must be an array");
    for (const auto& game : games) field<GameId>(game, "game_id");
    ImportReport report;
    for (const auto& game : games) {
        try {
            const auto record = game_from_row(game);
            if (expected && record.rules.board_size != *expected)
                throw FieldError("board_size", "expected " + std::to_string(expected->side()) +
                                               ", got " + std::to_string(record.rules.board_size.side()));
            pools.add_game(record, report);
        } catch (const FieldError& e) {
            report.rejected.push_back({field<GameId>(game, "game_id"), e.name, std::nullopt, e.what()});
        }
    }
    auto rejected = Json::array();
    for (const auto& r : report.rejected) {
        Json item{{"game_id", r.game_id}, {"field", r.field}, {"reason", r.reason}};
        if (r.line) item["line"] = *r.line;
        rejected.push_back(std::move(item));
    }
    return {{"accepted", report.accepted}, {"duplicates", report.duplicates}, {"rejected", std::move(rejected)}};
}

}  // namespace xiaqi::engine
