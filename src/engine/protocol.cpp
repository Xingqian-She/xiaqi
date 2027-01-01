#include "engine/protocol.h"
#include <numeric>

namespace xiaqi::engine {
namespace {

Json histogram(const std::map<int64_t,int64_t>& counts) {
    Json result = Json::object();
    for (const auto& [key,count] : counts) result[std::to_string(key)] = count;
    return result;
}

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

Json effective_settings(const Settings& settings) {
    auto by_size = Json::object();
    for (const auto& [n, options] : settings.selfplay_by_size) {
        by_size[std::to_string(n)] = {
            {"board_size",n},{"komi",options.rules.komi},{"max_moves",options.rules.max_moves},
            {"ko_rule",kPositionalKoRule},{"parallel_games",options.parallel_games},
            {"budget_mode",options.search.budget_mode == SearchBudgetMode::Mixed ? "mixed" : "fixed"},
            {"encoder_cache_bytes",options.encoder_cache.bytes},{"trace_encoder",options.encoder_cache.trace},
            {"resign_turns",options.resignation.turns}
        };
        by_size[std::to_string(n)].update(implementation_fields(options));
    }
    const auto& m = settings.model;
    Json model{{"width",m.width},{"heads",m.heads},{"ffn_width",m.ffn_width},
               {"representation_layers",m.representation_layers},{"dynamics_layers",m.dynamics_layers},
               {"prediction_layers",m.prediction_layers},{"latent_tokens",m.latent_tokens},
               {"value_hidden_dim",m.value_hidden_dim},{"board_rope_base",m.board_rope_base},
               {"depth_rope_base",m.depth_rope_base},{"layer_scale",m.layer_scale}};
    return {{"seed",settings.seed},{"selfplay_seed",settings.selfplay_seed},{"width",m.width},{"model",std::move(model)},
            {"trial_thresholds",kTrialThresholds},{"by_size",std::move(by_size)}};
}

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

Json encoder_budget_fields(const EncoderCacheStats& cache) {
    Json result{{"configured_bytes",cache.configured_bytes},{"limit_bytes",cache.limit},
                {"slots",cache.slots},{"row_bytes",cache.row_bytes},{"rows_per_slot",cache.rows_per_slot}};
    auto memory = [](const CacheMemory& m) -> Json {
        return {{"free_bytes",m.free},{"allocated_bytes",m.allocated},{"reserved_bytes",m.reserved}};
    };
    if (cache.before_release) result["before_release"] = memory(*cache.before_release);
    if (cache.after_release) result["after_release"] = memory(*cache.after_release);
    const auto& b = cache.fixed;
    Json fixed{{"requested",cache_mode_name(b.requested)},{"actual",cache_mode_name(b.actual)},{"fallback_reason",b.fallback_reason},
               {"required_bytes",b.required},{"forward_reserve_bytes",b.forward_reserve},
               {"self_kv_bytes",b.self_kv},{"z_bytes",b.z},{"root_kv_bytes",b.root_kv}};
    if (b.before_release) fixed["before_release"] = memory(*b.before_release);
    if (b.after_release) fixed["after_release"] = memory(*b.after_release);
    result["fixed"] = std::move(fixed);
    return result;
}

Json collection_fields(const SelfPlay& collection) {
    const auto& options = collection.options();
    Json result = implementation_fields(options);
    result["board_size"] = options.rules.board_size.side();
    result["completed_games"] = collection.completed();
    result["started_games"] = collection.started();
    if (const auto& report = collection.trial_report())
        result["resignation"] = trial_fields(*report,options.resignation);
    result["budget_mode"] = options.search.budget_mode == SearchBudgetMode::Mixed ? "mixed" : "fixed";
    result["fixed_budget"] = options.search.fixed_budget;
    result["fast_budget"] = options.search.fast_budget;
    result["slow_budget"] = options.search.slow_budget;
    result["simulations"] = collection.simulations();
    result["prepared_roots"] = collection.prepared_roots();
    result["cache_bytes"] = collection.cache_bytes();
    const auto& c = collection.encoder_stats();
    auto cache = encoder_budget_fields(c);
    cache.update({{"peak_bytes",c.peak},{"requests",c.requests},{"hits",c.hits},
        {"boundary_requests",c.boundary_requests},{"boundary_hits",c.boundary_hits},{"evictions",c.evictions}});
    result["encoder_cache"] = std::move(cache);
    const auto& stats = collection.inference_stats();
    auto forward = [](const ForwardCounts& c) -> Json {
        return {{"batches",c.batches},{"samples",c.samples},{"batch_sizes",histogram(c.batch_sizes)},
                {"milliseconds",c.milliseconds}};
    };
    result["forwards"] = {{"encoder",forward(stats.encoder)},{"prepare",forward(stats.preparation)},
        {"decoder_root",forward(stats.root_decoder)},{"decoder_prefix",forward(stats.prefix_decoder)},
        {"dynamics",forward(stats.dynamics)},{"prediction",forward(stats.prediction)},
        {"gather",forward(stats.gather)},{"write",forward(stats.write)}};
    result["inference"] = {{"dynamics_groups",stats.dynamics_groups},{"padded_groups",stats.padded_groups},
        {"history_padding",stats.history_padding},{"root_reuses",stats.root_reuses},
        {"slot_views",stats.slot_views},{"slot_gathers",stats.slot_gathers},
        {"segment_roots",stats.segment_roots},{"local_depths",histogram(stats.leaf_depths)},
        {"new_leaves",histogram(collection.new_leaves())}};
    result["graph"] = {{"batches",stats.graph_batches},{"rows",stats.graph_rows},{"padding",stats.graph_padding},
                       {"encoder_rows",stats.graph_encoded},{"root_rows",stats.graph_roots},
                       {"segment_prefix_rows",stats.graph_segment_prefixes},{"max_exact_rows",stats.graph_exact_rows},
                       {"max_rows",stats.graph_max_rows},{"max_groups",stats.graph_max_groups},
                       {"setup_ms",stats.graph_setup_ms},{"fallback_reason",stats.graph_fallback}};
    if (!collection.probe_backups().empty()) result["probe_backups"] = collection.probe_backups();
    const auto& b = collection.batching_stats();
    const auto& limits = options.batching;
    result["batching"] = {
        {"encoder_batch_size",limits.encoder_batch_size},{"decoder_batch_size",limits.decoder_batch_size},
        {"encoder_batch_threshold",limits.encoder_batch_threshold},{"encoder_trigger",limits.encoder_trigger()},
        {"encoder_max_wait_rounds",limits.encoder_max_wait_rounds},{"rounds",b.rounds},
        {"pending",collection.queued_encodings()},{"wait_rounds",histogram(b.wait_rounds)},{"wait_ms",b.wait_ms},
        {"triggers",{{"initial",b.initial},{"threshold",b.threshold},{"max_wait",b.max_wait},{"no_ready",b.no_ready}}}
    };
    const auto& timing = collection.timing();
    const auto& rules = timing.rules;
    result["rules_ms"] = rules.copy_ms + rules.play_ms + rules.legal_ms + rules.observation_ms;
    result["rule_timing_ms"] = {{"copy",rules.copy_ms},{"play",rules.play_ms},{"legal",rules.legal_ms},{"observation",rules.observation_ms}};
    if (options.profile) {
        auto counts = [](const LegalStats& c) {
            return Json{{"reference",c.reference},{"fast",c.fast},{"empty_points",c.empty_points},{"shortcuts",c.shortcuts}};
        };
        result["legal_calls"] = {{"root",counts(timing.root_actions)},{"leaf",counts(rules.leaf_actions)}};
        auto plays = [](const PlayCounts& c) { return Json{{"reference",c.reference},{"fast",c.fast}}; };
        result["play_calls"] = {{"root",plays(timing.root_plays)},{"leaf",plays(rules.leaf_plays)}};
        result["search_cpu_ms"] = {{"select",timing.select_ms},{"replay",timing.replay_ms},
                                   {"complete",timing.complete_ms},{"root_legal",timing.root_legal_ms},
                                   {"finish",timing.finish_ms}};
    }
    auto depths = collection.backup_depths();
    while (depths.size() > 1 && depths.back() == 0) depths.pop_back();
    result["backup_depths"] = depths;
    result["root_backups"] = std::accumulate(depths.begin(),depths.end(),int64_t{0});
    return result;
}

Json import_games(ReplayPools& pools, const Json& games, std::optional<BoardSize> expected, const Settings& settings) {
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
            if (settings.origin.experiment != "-") {
                const auto& rules = settings.selfplay_for(record.rules.board_size).rules;
                if (record.rules.komi != rules.komi)
                    throw FieldError("komi", "expected " + std::to_string(rules.komi));
                if (record.rules.max_moves != rules.max_moves)
                    throw FieldError("max_moves", "expected " + std::to_string(rules.max_moves));
            }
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
