#include "engine/protocol.h"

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
}  // namespace

Settings read_settings(const Json& config) {
    for (auto name : {"engine", "model", "optimizer", "training", "pool", "selfplay"})
        if (!config.at(name).is_object()) throw std::invalid_argument(std::string("expected object: ") + name);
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
    option(m, "encoder_layers", s.model.encoder_layers);
    option(m, "decoder_layers", s.model.decoder_layers);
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
    s.training.batch_size = take<int64_t>(t, "batch_size");
    s.training.mini_batch_size = take<int64_t>(t, "mini_batch_size");
    s.training.unroll = take<int>(t, "unroll");
    {
        auto p = config.at("selfplay");
        if (!p.is_object()) throw std::invalid_argument("expected selfplay object");
        auto& search = s.selfplay.search;
        std::string mode = "fixed";
        option(p,"budget_mode",mode);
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
        bool baseline = false;
        option(p,"benchmark_baseline",baseline);
        checked(p,"selfplay");
        if (!search.segment_length && (!baseline || s.origin.experiment != "-"))
            throw std::invalid_argument("segment_length=0 is restricted to isolated benchmarks");
        s.selfplay.validate();
        s.training.min_policy_visits = search.policy_visit_threshold();
        if (t.contains("min_policy_visits") && take<int64_t>(t,"min_policy_visits") != s.training.min_policy_visits)
            throw std::invalid_argument("min_policy_visits conflicts with selfplay budget_mode");
    }
    checked(t,"training");
    auto pool = config.at("pool");
    s.pool = {take<int64_t>(pool,"target_windows"), take<int64_t>(pool,"min_train_windows")};
    checked(pool,"pool");
    if (s.training.batch_size > s.pool.target_windows)
        throw std::invalid_argument("batch_size exceeds target_windows");
    s.model.validate();
    s.optimizer.validate();
    ReplayBuffer{s.pool};
    if (s.training.batch_size < 1 || s.training.mini_batch_size < 1 ||
        s.training.batch_size % s.training.mini_batch_size || s.training.unroll < 0 ||
        s.training.min_policy_visits < 1)
        throw std::invalid_argument("invalid training batch_size, mini_batch_size, unroll or min_policy_visits");
    return s;
}

}  // namespace xiaqi::engine
