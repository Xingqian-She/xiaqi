#include "engine/protocol.h"

namespace xiaqi::engine {
namespace {

Json loss_fields(LossMean value) { return {{"count", value.count}, {"mean", value.mean}}; }

Json review_fields(const GameReview& review) {
    Json turns = Json::array(), hits = Json::array();
    for (const auto& turn : review.turns) {
        Json action = nullptr;
        if (turn.action) {
            const auto& a = *turn.action;
            const auto& edge = a.selected.edge;
            action = {{"id",edge.action},{"p",edge.prior},{"p_model",a.model_prior},{"p_logit",a.logit},
                      {"p_noise",a.noise ? Json(*a.noise) : Json(nullptr)},{"v",a.selected.child_value},
                      {"terminal",a.selected.terminal},{"mean",edge.mean_value},{"count",edge.visits},
                      {"utility",edge.mean_utility},{"score_mean",edge.score_mean},{"score_stdev",edge.score_stdev()}};
        }
        turns.push_back({{"time_ms",turn.time_ms},{"action",std::move(action)},
                         {"root",{{"v",turn.initial.mean_value},{"mean",turn.backed.mean_value},{"count",turn.visits},
                                  {"utility",turn.backed.mean_utility},{"score_mean",turn.backed.score_mean},
                                  {"score_stdev",turn.backed.score_stdev()},{"score_center",turn.center},
                                  {"model_score_mean",turn.initial.score_mean},{"model_score_stdev",turn.initial.score_stdev()}}}});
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
    Json heads = Json::object();
    const auto& names = kLossNames;
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& h = metrics.heads[i];
        auto depths = Json::array();
        for (auto value : h.by_depth) depths.push_back(loss_fields(value));
        heads[names[i]] = {{"weight", kLossWeights[i]}, {"full", loss_fields(h.full)}, {"by_depth", std::move(depths)}};
    }
    Json result{{"model_step", metrics.model_step}, {"learning_rate", metrics.learning_rate}, {"total_loss", metrics.total_loss},
                {"heads", std::move(heads)}, {"gradient_norm", metrics.gradient_norm}, {"clipped", metrics.clipped}};
    if (metrics.peak_allocated_bytes) {
        result["peak_allocated_bytes"] = *metrics.peak_allocated_bytes;
        result["peak_reserved_bytes"] = *metrics.peak_reserved_bytes;
    }
    if (metrics.score_mae_points) {
        result["score_mae_points"] = *metrics.score_mae_points;
        result["score_rmse_points"] = *metrics.score_rmse_points;
        result["mean_gap_points"] = *metrics.mean_gap_points;
        result["stdev_gap_points"] = *metrics.stdev_gap_points;
        result["predicted_stdev_points"] = *metrics.predicted_stdev_points;
    }
    return result;
}

Json finished_fields(const FinishedGame& finished) {
    const auto& g = finished.record;
    std::string ending;
    switch (g.end_reason) {
        case EndReason::TwoPasses: ending = "two_passes"; break;
        case EndReason::MoveLimit: ending = "move_limit"; break;
        case EndReason::Resignation: ending = "resignation"; break;
    }
    Json event{{"event","game_finished"},{"local_game_id","g"+std::to_string(finished.local_id)},
            {"fast_moves",finished.fast_moves},{"slow_moves",finished.slow_moves},
            {"game",{{"board_size",g.board_size},{"komi",g.rules.komi},{"max_moves",g.rules.max_moves},
                     {"model_step",g.model_step},{"ko_rule",g.ko_rule},{"black_result",g.black_result},
                     {"end_reason",ending},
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

Json import_games(ReplayBuffer& pool, const Json& games) {
    if (!games.is_array()) throw std::invalid_argument("games must be an array");
    for (const auto& game : games) field<GameId>(game, "game_id");
    std::vector<GameId> accepted, duplicates;
    auto rejected = Json::array();
    std::vector<GameRecord> records;
    auto flush = [&] {
        auto result = pool.add_games(records);
        accepted.insert(accepted.end(), result.accepted.begin(), result.accepted.end());
        duplicates.insert(duplicates.end(), result.duplicates.begin(), result.duplicates.end());
        for (const auto& r : result.rejected) {
            Json item{{"game_id", r.game_id}, {"field", r.field}, {"reason", r.reason}};
            if (r.line) item["line"] = *r.line;
            rejected.push_back(std::move(item));
        }
        records.clear();
    };
    for (const auto& game : games) {
        try {
            records.push_back(game_from_row(game));
        } catch (const FieldError& e) {
            flush();
            rejected.push_back({{"game_id", game.at("game_id")}, {"reason", e.what()}, {"field", e.name}});
        }
    }
    flush();
    return {{"accepted", accepted}, {"duplicates", duplicates}, {"rejected", std::move(rejected)},
            {"status", pool_fields(pool.status())}};
}

}  // namespace xiaqi::engine
