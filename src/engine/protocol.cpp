#include "engine/protocol.h"

namespace xiaqi::engine {
namespace {

template<typename T>
void option(const Json& object, const char* key, T& value) {
    if (object.contains(key)) value = field<T>(object, key);
}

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
                      {"terminal",a.selected.terminal},{"mean",edge.mean_value},{"count",edge.visits}};
        }
        turns.push_back({{"time_ms",turn.time_ms},{"action",std::move(action)},
                         {"root",{{"v",turn.value},{"mean",turn.mean},{"count",turn.visits}}}});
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

Settings read_settings(const Json& config) {
    for (auto name : {"engine", "model", "optimizer", "training", "pool"})
        if (!config.at(name).is_object()) throw std::invalid_argument(std::string("expected object: ") + name);
    Settings s;
    const auto& engine = config.at("engine");
    s.device = torch::Device(field<std::string>(engine, "device"));
    s.seed = field<int64_t>(engine, "seed");
    s.selfplay_seed = s.seed;
    option(engine, "selfplay_seed", s.selfplay_seed);
    const auto& m = config.at("model");
    option(m, "width", s.model.width);
    option(m, "heads", s.model.heads);
    option(m, "ffn_width", s.model.ffn_width);
    option(m, "encoder_layers", s.model.encoder_layers);
    option(m, "decoder_layers", s.model.decoder_layers);
    option(m, "board_rope_base", s.model.board_rope_base);
    option(m, "depth_rope_base", s.model.depth_rope_base);
    option(m, "layer_scale", s.model.layer_scale);
    const auto& a = config.at("optimizer");
    option(a, "lr", s.optimizer.lr);
    option(a, "warmup_steps", s.optimizer.warmup_steps);
    option(a, "beta1", s.optimizer.beta1);
    option(a, "beta2", s.optimizer.beta2);
    option(a, "eps", s.optimizer.eps);
    option(a, "weight_decay", s.optimizer.weight_decay);
    option(a, "amsgrad", s.optimizer.amsgrad);
    const auto& t = config.at("training");
    s.training.batch_size = field<int64_t>(t, "batch_size");
    s.training.mini_batch_size = field<int64_t>(t, "mini_batch_size");
    s.training.unroll = field<int>(t, "unroll");
    if (config.contains("selfplay")) {
        const auto& p = config.at("selfplay");
        if (!p.is_object()) throw std::invalid_argument("expected selfplay object");
        auto& search = s.selfplay.search;
        auto mode = p.value("budget_mode",std::string("fixed"));
        if (mode == "mixed") search.budget_mode = SearchBudgetMode::Mixed;
        else if (mode != "fixed") throw std::invalid_argument("unknown budget_mode: "+mode);
        option(p,"max_depth",search.max_depth);
        option(p,"segment_length",search.segment_length);
        option(p,"root_noise_fraction",search.noise_fraction);
        option(p,"root_noise_concentration",search.noise_concentration);
        option(p,"temperature",search.temperature);
        option(p,"fixed_budget",search.fixed_budget);
        option(p,"fast_budget",search.fast_budget);
        option(p,"slow_budget",search.slow_budget);
        option(p,"slow_probability",search.slow_probability);
        option(p,"parallel_games",s.selfplay.parallel_games);
        option(p,"inference_batch_size",s.selfplay.inference_batch_size);
        option(p,"profile_search",s.selfplay.profile);
        auto& cache = s.selfplay.encoder_cache;
        option(p,"encoder_cache_bytes",cache.bytes);
        option(p,"forward_reserve_bytes",cache.forward_reserve_bytes);
        option(p,"cache_across_moves",cache.across_moves);
        option(p,"cache_lru",cache.lru);
        option(p,"trace_encoder",cache.trace);
        auto& resign = s.selfplay.resignation;
        option(p,"resign_enabled",resign.enabled);
        option(p,"resign_threshold",resign.threshold);
        option(p,"resign_turns",resign.turns);
        option(p,"resign_disable_probability",resign.disable_probability);
        option(p,"use_kv_cache",s.selfplay.use_kv_cache);
        option(p,"max_moves",s.selfplay.rules.max_moves);
        option(p,"komi",s.selfplay.rules.komi);
        s.selfplay.validate();
        s.training.min_policy_visits = search.policy_visit_threshold();
        if (t.contains("min_policy_visits") && field<int64_t>(t,"min_policy_visits") != s.training.min_policy_visits)
            throw std::invalid_argument("min_policy_visits conflicts with selfplay budget_mode");
    } else s.training.min_policy_visits = field<int64_t>(t, "min_policy_visits");
    s.pool = {field<int64_t>(config.at("pool"), "target_windows"),
              field<int64_t>(config.at("pool"), "min_train_windows")};
    s.model.validate();
    s.optimizer.validate();
    ReplayBuffer{s.pool};
    if (s.training.batch_size < 1 || s.training.mini_batch_size < 1 ||
        s.training.batch_size % s.training.mini_batch_size || s.training.unroll < 0 ||
        s.training.min_policy_visits < 1)
        throw std::invalid_argument("invalid training batch_size, mini_batch_size, unroll or min_policy_visits");
    return s;
}

Json pool_fields(ReplayBufferStatus s) {
    return {{"game_count", s.game_count}, {"window_count", s.window_count}, {"ready", s.ready}};
}

Json metric_fields(const TrainMetrics& metrics) {
    Json heads = Json::object();
    constexpr std::array names{"policy", "value", "score"};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& h = metrics.heads[i];
        auto depths = Json::array();
        for (auto value : h.by_depth) depths.push_back(loss_fields(value));
        heads[names[i]] = {{"weight", kLossWeights[i]}, {"full", loss_fields(h.full)}, {"by_depth", std::move(depths)}};
    }
    Json result{{"model_step", metrics.model_step}, {"learning_rate", metrics.learning_rate}, {"total_loss", metrics.total_loss},
                {"heads", std::move(heads)}, {"gradient_norm", metrics.gradient_norm}, {"clipped", metrics.clipped}};
    if (metrics.score_mae_points) result["score_mae_points"] = *metrics.score_mae_points;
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
