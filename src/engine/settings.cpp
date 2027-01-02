#include "engine/settings.h"

namespace xiaqi::engine {
namespace {
// 在配置副本中消费键。新增选项只有一个声明位置，拼错的键一定会剩下。
template<typename T>
T take(Json& object, const char* key) {
    auto value = field<T>(object,key);
    object.erase(key);
    return value;
}
template<typename T>
void option(Json& object, const char* key, T& value) {
    if (object.contains(key)) value = take<T>(object,key);
}
void checked(const Json& object, const char* section) {
    if (!object.empty()) throw std::invalid_argument(std::string("unknown option: ") + section + "." + object.begin().key());
}

constexpr std::pair<BoardImpl,const char*> boards[] = {
    {BoardImpl::Reference,"reference"}, {BoardImpl::Fast,"fast"}
};
constexpr std::pair<MctsSelection,const char*> selections[] = {
    {MctsSelection::Full,"full"}, {MctsSelection::RankedRoot,"ranked_root"}
};
constexpr std::pair<CacheMode,const char*> modes[] = {
    {CacheMode::FullPrefix,"full_prefix"}, {CacheMode::RootProjection,"root_projection"}, {CacheMode::Branch,"branch_a"}
};

template<class T, size_t N>
void choice(Json& object, const char* key, T& value, const std::pair<T,const char*> (&names)[N]) {
    if (!object.contains(key)) return;
    const auto text = take<std::string>(object,key);
    for (const auto& [mode,name] : names) {
        if (text == name) {
            value = mode;
            return;
        }
    }
    throw FieldError(key,"unknown implementation: " + text);
}

template<class T, size_t N>
const char* name_of(T value, const std::pair<T,const char*> (&names)[N]) {
    for (const auto& [mode,name] : names) if (mode == value) return name;
    throw std::logic_error("invalid implementation");
}

ReplayBufferConfig read_pool(Json pool) {
    ReplayBufferConfig config{take<int64_t>(pool, "target_windows"), take<int64_t>(pool, "min_train_windows")};
    checked(pool, "pool");
    return config;
}

// 两层复用同一套字段和类型检查。跨字段约束要等两层叠加后再校验。
void apply_selfplay(Json p, SelfPlayOptions& options) {
    if (!p.is_object()) throw std::invalid_argument("expected selfplay object");
    auto& search = options.search;
    if (p.contains("budget_mode")) {
        const auto mode = take<std::string>(p, "budget_mode");
        if (mode == "mixed") search.budget_mode = SearchBudgetMode::Mixed;
        else if (mode == "fixed") search.budget_mode = SearchBudgetMode::Fixed;
        else throw std::invalid_argument("unknown budget_mode: " + mode);
    }
    option(p, "max_depth", search.max_depth);
    option(p, "segment_length", search.segment_length);
    option(p, "root_noise_fraction", search.noise_fraction);
    option(p, "root_noise_concentration", search.noise_concentration);
    option(p, "temperature", search.temperature);
    option(p, "fixed_budget", search.fixed_budget);
    option(p, "fast_budget", search.fast_budget);
    option(p, "slow_budget", search.slow_budget);
    option(p, "slow_probability", search.slow_probability);
    option(p, "parallel_games", options.parallel_games);
    auto& batch = options.batching;
    option(p, "encoder_batch_size", batch.encoder_batch_size);
    option(p, "decoder_batch_size", batch.decoder_batch_size);
    option(p, "encoder_batch_threshold", batch.encoder_batch_threshold);
    option(p, "encoder_max_wait_rounds", batch.encoder_max_wait_rounds);
    option(p, "profile_search", options.profile);
    auto& cache = options.encoder_cache;
    option(p, "encoder_cache_bytes", cache.bytes);
    option(p, "forward_reserve_bytes", cache.forward_reserve_bytes);
    option(p, "cache_across_moves", cache.across_moves);
    option(p, "cache_lru", cache.lru);
    option(p, "trace_encoder", cache.trace);
    auto& resign = options.resignation;
    option(p, "resign_enabled", resign.enabled);
    option(p, "resign_threshold", resign.threshold);
    option(p, "resign_turns", resign.turns);
    option(p, "resign_disable_probability", resign.disable_probability);
    choice(p,"board_impl",options.board_impl,boards);
    choice(p,"mcts_selection",options.mcts_selection,selections);
    if (p.contains("use_kv_cache")) {
        if (p.contains("inference_cache"))
            throw FieldError("inference_cache","cannot combine with use_kv_cache in the same table");
        options.inference_cache = take<bool>(p,"use_kv_cache") ? CacheMode::Branch : CacheMode::FullPrefix;
    }
    choice(p,"inference_cache",options.inference_cache,modes);
    option(p,"cuda_graphs",options.cuda_graphs);
    option(p, "max_moves", options.rules.max_moves);
    option(p, "komi", options.rules.komi);
    if (p.contains("temperature_end")) search.temperature_end = take<double>(p, "temperature_end");
    checked(p, "selfplay");
}

void read_selfplay(Json common, Settings& settings) {
    common.erase("board_size");
    Json overrides = Json::object();
    if (common.contains("by_size")) {
        overrides = std::move(common.at("by_size"));
        common.erase("by_size");
        if (!overrides.is_object()) throw std::invalid_argument("expected selfplay.by_size table");
    }
    for (const auto& pool : settings.pools) {
        const auto size = pool.board_size;
        const auto key = std::to_string(size.side());
        SelfPlayOptions options;
        options.rules = GoRules{size};
        try {
            apply_selfplay(common, options);
            if (overrides.contains(key)) {
                apply_selfplay(std::move(overrides.at(key)), options);
                overrides.erase(key);
            }
            options.validate();
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("selfplay (board_size=" + key + "): " + e.what());
        }
        settings.selfplay_by_size.emplace(size.side(), std::move(options));
    }
    if (!overrides.empty())
        throw FieldError("selfplay.by_size." + overrides.begin().key(), "expected a configured pool board_size");
}

void read_batch_sizes(Json& object, StepOptions& options) {
    options.batch_size = take<int64_t>(object, "batch_size");
    options.mini_batch_size = take<int64_t>(object, "mini_batch_size");
}
}  // namespace

const char* cache_mode_name(CacheMode mode) {
    return name_of(mode,modes);
}

Json implementation_fields(const SelfPlayOptions& options) {
    return {{"board_impl",name_of(options.board_impl,boards)},
            {"mcts_selection",name_of(options.mcts_selection,selections)},
            {"inference_cache",cache_mode_name(options.inference_cache)},{"cuda_graphs",options.cuda_graphs}};
}

const SelfPlayOptions& Settings::selfplay_for(BoardSize size) const {
    const auto it = selfplay_by_size.find(size.side());
    if (it == selfplay_by_size.end())
        throw FieldError("board_size", "unconfigured pool board_size: " + std::to_string(size.side()));
    return it->second;
}

std::vector<PoolBatch> read_batches(const Json& batches, const Settings& settings) {
    if (!batches.is_array()) throw std::invalid_argument("batches must be an array");
    std::vector<PoolBatch> plan;
    for (auto item : batches) {
        const auto size = read_board_size(item);
        item.erase("board_size");
        auto options = settings.training;
        options.min_policy_visits = settings.selfplay_for(size).search.policy_visit_threshold();
        read_batch_sizes(item, options);
        option(item, "unroll", options.unroll);
        option(item, "min_policy_visits", options.min_policy_visits);
        checked(item, "batches");
        plan.push_back({size, options});
    }
    return plan;
}

Settings read_settings(const Json& config) {
    for (auto name : {"engine", "model", "optimizer", "training", "selfplay"})
        if (!config.at(name).is_object()) throw std::invalid_argument(std::string("expected object: ") + name);
    if (config.contains("pool") == config.contains("pools"))
        throw std::invalid_argument("require exactly one of pool or pools");
    if (config.size() != 6) throw std::invalid_argument("unknown settings section");
    Settings s;
    auto engine = config.at("engine");
    s.device = torch::Device(take<std::string>(engine, "device"));
    s.seed = take<int64_t>(engine, "seed");
    s.selfplay_seed = s.seed;
    option(engine, "selfplay_seed", s.selfplay_seed);
    option(engine, "experiment_id", s.origin.experiment);
    option(engine, "config_hash", s.origin.config);
    checked(engine,"engine");
    auto m = config.at("model");
    option(m, "width", s.model.width);
    option(m, "heads", s.model.heads);
    option(m, "ffn_width", s.model.ffn_width);
    option(m, "representation_layers", s.model.representation_layers);
    option(m, "dynamics_layers", s.model.dynamics_layers);
    option(m, "prediction_layers", s.model.prediction_layers);
    option(m, "latent_tokens", s.model.latent_tokens);
    option(m, "value_hidden_dim", s.model.value_hidden_dim);
    option(m, "board_rope_base", s.model.board_rope_base);
    option(m, "depth_rope_base", s.model.depth_rope_base);
    option(m, "layer_scale", s.model.layer_scale);
    checked(m,"model");
    auto a = config.at("optimizer");
    option(a, "lr", s.optimizer.lr);
    option(a, "warmup_steps", s.optimizer.warmup_steps);
    option(a, "beta1", s.optimizer.beta1);
    option(a, "beta2", s.optimizer.beta2);
    option(a, "eps", s.optimizer.eps);
    option(a, "weight_decay", s.optimizer.weight_decay);
    option(a, "amsgrad", s.optimizer.amsgrad);
    checked(a,"optimizer");
    auto t = config.at("training");
    read_batch_sizes(t, s.training);
    s.training.unroll = take<int>(t, "unroll");
    const auto& selfplay = config.at("selfplay");
    if (selfplay.contains("board_size")) s.default_size = read_board_size(selfplay);
    if (config.contains("pool")) {
        s.pools.push_back({s.default_size, read_pool(config.at("pool"))});
    } else {
        const auto& pools = config.at("pools");
        if (!pools.is_array()) throw std::invalid_argument("pools must be an array");
        for (auto pool : pools) {
            const auto size = read_board_size(pool);
            pool.erase("board_size");
            s.pools.push_back({size, read_pool(std::move(pool))});
        }
    }
    const ReplayPools pools(s.pools);
    read_selfplay(selfplay, s);
    s.training.min_policy_visits = s.selfplay_for(s.default_size).search.policy_visit_threshold();
    if (t.contains("min_policy_visits") && take<int64_t>(t, "min_policy_visits") != s.training.min_policy_visits)
        throw std::invalid_argument("min_policy_visits conflicts with default selfplay budget_mode");
    checked(t, "training");
    // 复用运行时的计划校验。启动时各池为空，只关心默认计划是否合法。
    training_deficits(pools, std::array{PoolBatch{s.default_size, s.training}});
    s.model.validate();
    s.optimizer.validate();
    return s;
}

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

}  // namespace xiaqi::engine
