#include "engine/session.h"
#include <ATen/DeviceAccelerator.h>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <numeric>

namespace xiaqi::engine {
namespace fs = std::filesystem;
namespace {

Json histogram(const std::map<int64_t,int64_t>& counts) {
    Json result = Json::object();
    for (const auto& [key,count] : counts) result[std::to_string(key)] = count;
    return result;
}

GoEnv probe_position(GoRules rules, const Json& history) {
    GoEnv env(rules);
    if (!history.is_array()) throw std::invalid_argument("expected an action array");
    for (const auto& item : history) {
        if (!item.is_number_integer() || item < 0 || item >= env.board_size().action_count() || !env.play(item.get<int>()))
            throw std::invalid_argument("invalid probe history");
    }
    if (env.result()) throw std::invalid_argument("probe root already terminal");
    return env;
}

}  // namespace

Session::Session(fs::path root, const Settings& settings)
    : root_(fs::canonical(root)), settings_(settings),
      trainer_(settings.model, settings.device, settings.optimizer, settings.seed, settings.origin), selfplay_seeds_(settings.selfplay_seed) {}

ReplayBufferStatus Session::pool_status() const {
    return pools_ ? pools_->at(settings_.default_size).status() : ReplayBufferStatus{};
}

Json Session::pool_states(bool include_games) const {
    auto states = Json::array();
    for (const auto& [size, config] : settings_.pools) {
        const auto* pool = pools_ ? &pools_->at(size) : nullptr;
        auto state = pool_fields(pool ? pool->status() : ReplayBufferStatus{});
        state["board_size"] = size.side();
        state["target_windows"] = config.target_windows;
        state["min_train_windows"] = config.min_train_windows;
        if (include_games) {
            auto games = Json::array();
            if (pool) {
                for (const auto& [id, count] : pool->retained_games())
                    games.push_back({{"game_id",id},{"move_count",count}});
            }
            state["games"] = std::move(games);
        }
        states.push_back(std::move(state));
    }
    return states;
}

std::vector<PoolBatch> Session::training_plan(const Json& request) const {
    if (request.contains("batches")) {
        if (request.contains("board_size")) throw FieldError("board_size", "cannot be combined with batches");
        return read_batches(request.at("batches"), settings_);
    }
    check_default_size(request);
    return {{settings_.default_size, settings_.training}};
}

std::vector<PoolDeficit> Session::deficits(std::span<const PoolBatch> plan) const {
    if (trainer_.optimizer_location() == OptimizerLocation::WeightsOnly) throw std::logic_error("training_state_required");
    if (trainer_.optimizer_location() == OptimizerLocation::FailedUpdate)
        throw std::logic_error("failed optimizer update requires checkpoint recovery");
    if (!pools_) return training_deficits(ReplayPools(settings_.pools), plan);
    return training_deficits(*pools_, plan);
}

TrainMetrics Session::update(std::span<const PoolBatch> plan, TrainingProgress progress) {
    const auto device = trainer_.model().device();
    if (device.is_cuda()) at::accelerator::resetPeakStats(device.index());
    auto metrics = trainer_.sample_and_train(pools_.value(), plan, progress);
    if (device.is_cuda()) {
        auto stats = at::accelerator::getDeviceStats(device.index());
        metrics.peak_allocated_bytes = stats.allocated_bytes[0].peak;
        metrics.peak_reserved_bytes = stats.reserved_bytes[0].peak;
    }
    current_.reset();
    return metrics;
}

void Session::check_default_size(const Json& request) const {
    if (!request.contains("board_size")) return;
    const auto actual = read_board_size(request);
    const auto expected = settings_.default_size;
    if (actual != expected)
        throw FieldError("board_size", "expected " + std::to_string(expected.side()) +
                         ", got " + std::to_string(actual.side()));
}

const SelfPlayOptions& Session::request_selfplay(const Json& request) const {
    return settings_.selfplay_for(request.contains("board_size") ? read_board_size(request) : settings_.default_size);
}

void Session::begin_selfplay(int games, const Json& request) {
    auto options = request_selfplay(request);
    if (games < 1) throw std::invalid_argument("games must be positive");
    if (request.contains("partial_round")) options.partial_round = field<bool>(request,"partial_round");
    if (request.contains("collection_id")) {
        auto serial = field<uint64_t>(request, "collection_id");
        if (!serial) throw std::invalid_argument("invalid collection_id");
        // 固定种子加奇数步长，64 位空间内不重用请求起点。
        selfplay_seeds_.seed(uint64_t(settings_.selfplay_seed) + (serial-1)*0x9e3779b97f4a7c15ULL);
    }
    collection_first_ = next_local_id_;
    if (request.contains("trial_resign")) options.trial_resign = field<bool>(request,"trial_resign");
    if (request.contains("resign_allowed") || request.contains("resign_threshold")) {
        const auto& indices = request.at("resign_allowed");
        auto& rule = options.resignation;
        rule.enabled = !request.at("resign_threshold").is_null();
        if (rule.enabled) {
            rule.threshold = field<double>(request,"resign_threshold");
            if (std::ranges::find(kTrialThresholds,rule.threshold) == kTrialThresholds.end())
                throw FieldError("resign_threshold","expected a trial threshold");
        }
        if (!indices.is_array() || (!rule.enabled && !indices.empty()))
            throw FieldError("resign_allowed","expected array, empty when disabled");
        options.resign_allowed.emplace();
        for (const auto& index : indices) {
            if (!index.is_number_integer() || index < 0 || index >= games)
                throw FieldError("resign_allowed","expected integer in [0,games)");
            options.resign_allowed->push_back(index.get<int>());
        }
    }
    if (request.contains("review_games")) {
        const auto& indices = request.at("review_games");
        if (!indices.is_array()) throw FieldError("review_games","expected array");
        for (const auto& index : indices) {
            if (!index.is_number_integer() || index < 0 || index >= games)
                throw FieldError("review_games","expected integer in [0,games)");
            options.review_games.push_back(index.get<int>());
        }
    }
    trainer_.stage_optimizer_cpu();
    auto& model = trainer_.model();
    if (model.device().is_cuda()) at::accelerator::resetPeakStats(model.device().index());
    collection_ = std::make_unique<SelfPlay>(model,options,games,step(),next_local_id_,selfplay_seeds_);
    next_local_id_ += games;
}

void Session::advance_selfplay(const OnFinishedGame& on_game) { collection_->advance(on_game); }

Json Session::end_selfplay() {
    Json result{{"completed_games",0}, {"model_step",step()}, {"model_version",version()}};
    if (!collection_) return result;
    const auto& options = collection_->options();
    result["board_size"] = options.rules.board_size.side();
    result["completed_games"] = collection_->completed();
    result["started_games"] = collection_->started();
    if (const auto& report = collection_->trial_report())
        result["resignation"] = trial_fields(*report,options.resignation);
    result["slow_budget"] = options.search.slow_budget;
    result["simulations"] = collection_->simulations();
    result["prepared_roots"] = collection_->prepared_roots();
    result["cache_bytes"] = collection_->cache_bytes();
    const auto& c = collection_->encoder_stats();
    result["encoder_cache"] = {{"limit_bytes",c.limit},{"peak_bytes",c.peak},{"requests",c.requests},{"hits",c.hits},
        {"boundary_requests",c.boundary_requests},{"boundary_hits",c.boundary_hits},{"evictions",c.evictions}};
    const auto& stats = collection_->inference_stats();
    auto forward = [](const ForwardCounts& c) -> Json {
        return {{"batches",c.batches},{"samples",c.samples},{"batch_sizes",histogram(c.batch_sizes)},
                {"milliseconds",c.milliseconds}};
    };
    result["forwards"] = {{"encoder",forward(stats.encoder)},{"prepare",forward(stats.preparation)},
        {"decoder_root",forward(stats.root_decoder)},{"decoder_prefix",forward(stats.prefix_decoder)}};
    const auto& b = collection_->batching_stats();
    const auto& limits = options.batching;
    result["batching"] = {
        {"encoder_batch_size",limits.encoder_batch_size},{"decoder_batch_size",limits.decoder_batch_size},
        {"encoder_batch_threshold",limits.encoder_batch_threshold},{"encoder_trigger",limits.encoder_trigger()},
        {"encoder_max_wait_rounds",limits.encoder_max_wait_rounds},{"rounds",b.rounds},
        {"pending",collection_->queued_encodings()},{"wait_rounds",histogram(b.wait_rounds)},{"wait_ms",b.wait_ms},
        {"triggers",{{"initial",b.initial},{"threshold",b.threshold},{"max_wait",b.max_wait},{"no_ready",b.no_ready}}}
    };
    const auto& rules = collection_->rule_timing();
    result["rules_ms"] = rules.copy_ms + rules.play_ms + rules.legal_ms + rules.observation_ms;
    result["rule_timing_ms"] = {{"copy",rules.copy_ms},{"play",rules.play_ms},{"legal",rules.legal_ms},{"observation",rules.observation_ms}};
    auto depths = collection_->backup_depths();
    while (depths.size() > 1 && depths.back() == 0) depths.pop_back();
    result["backup_depths"] = depths;
    result["root_backups"] = std::accumulate(depths.begin(),depths.end(),int64_t{0});
    collection_.reset();
    auto device = trainer_.model().device();
    if (device.is_cuda()) {
        auto stats = at::accelerator::getDeviceStats(device.index());
        result["peak_allocated_bytes"] = stats.allocated_bytes[0].peak;
        result["peak_reserved_bytes"] = stats.reserved_bytes[0].peak;
        result["allocated_after_release"] = stats.allocated_bytes[0].current;
    }
    return result;
}

fs::path Session::save_path() const {
    if (fs::is_symlink(root_ / "checkpoints")) throw std::invalid_argument("invalid checkpoint directory");
    std::ostringstream name;
    name << "state-" << std::setw(6) << std::setfill('0') << step() << "-" << snapshot_token() << ".pt";
    return root_ / "checkpoints" / name.str();
}

Json Session::checkpoint_fields(const CheckpointInfo& info) const {
    auto path = info.path.lexically_relative(root_);
    if (path.empty() || *path.begin() == "..") path = info.path;
    const auto& p = info.origin.progress;
    return {{"model_step",info.model_step},{"path",path.generic_string()},{"snapshot_id",info.snapshot_id},
            {"model_version",info.origin.version},{"experiment_id",info.origin.experiment},{"config_hash",info.origin.config},
            {"game_id",p.game_id},{"plan_steps",p.plan_steps},{"weights_only",info.weights_only}};
}

Json Session::last_checkpoint() const {
    const auto& info = trainer_.last_checkpoint();
    return info ? checkpoint_fields(*info) : Json(nullptr);
}

Json Session::save(bool quitting) {
    if (quitting && trainer_.optimizer_location() == OptimizerLocation::WeightsOnly)
        return {{"model_step", step()}, {"saved", false}};
    if (current_ && trainer_.optimizer_location() != OptimizerLocation::FailedUpdate) {
        try {
            verify_checkpoint(*current_, settings_.model);
            auto result = checkpoint_fields(*current_);
            if (quitting) result["saved"] = false;
            return result;
        } catch (const std::exception&) {
            // 文件可能已被移动或替换。有完整内存状态时可重新写成正式恢复点。
        }
    }
    const auto previous = trainer_.last_checkpoint();
    current_ = trainer_.save_checkpoint(save_path());
    bool written = previous != current_;
    if (written) last_save_error_ = nullptr;
    auto result = checkpoint_fields(*current_);
    if (quitting) result["saved"] = written;
    return result;
}

Json Session::unload_optimizer(const Json& args) {
    auto target = args.value("target", std::string("cpu"));
    if (target == "cpu") trainer_.stage_optimizer_cpu();
    else if (target == "disk") {
        auto previous = trainer_.last_checkpoint();
        if (auto file = trainer_.unload_optimizer_to_disk(save_path())) {
            current_ = file;
            if (previous != file) last_save_error_ = nullptr;
            return checkpoint_fields(*file);
        }
    } else throw std::invalid_argument("target must be cpu or disk");
    if (trainer_.optimizer_location() == OptimizerLocation::Disk && current_) return checkpoint_fields(*current_);
    return {{"model_step", step()}};
}

Json Session::command(const std::string& name, const Json& args, const Json& task) {
    if (name == "export_weights") {
        auto dir = root_ / "weights";
        if (fs::is_symlink(dir)) throw std::invalid_argument("invalid weights directory");
        std::ostringstream stem;
        stem << "step-" << std::setw(6) << std::setfill('0') << step();
        auto path = dir / (stem.str()+".pt");
        if (args.value("reuse",false)) {
            for (const auto& prior : {path, dir / (stem.str()+"-"+version()+".pt")}) {
                if (fs::is_symlink(prior)) throw std::invalid_argument("invalid weights path");
                if (!fs::exists(prior)) continue;
                auto info = verify_weights(prior,settings_.model);
                if (info.model_step == step() && info.origin == trainer_.origin()) return checkpoint_fields(info);
                if (prior != path) throw std::invalid_argument("conflicting weights identity");
            }
        }
        if (fs::exists(path)) path = dir / (stem.str()+"-"+version()+".pt");
        return checkpoint_fields(write_weights(path,trainer_.model(),step(),trainer_.origin()));
    }
    if (name == "eval_move") {
        check_default_size(args);
        auto env = probe_position(settings_.selfplay_for(settings_.default_size).rules,args.at("prefix"));
        // 换色对弈统一预算并使用默认段长，双方各自的采棋参数不带入比赛。
        auto move = search_and_play(env,model_root_evaluator(trainer_.model()),SearchLimits{field<int>(args,"budget")});
        Json result{{"board_size",env.board_size().side()}, {"action",move->move.action},
                    {"v",move->root_value}, {"terminal",env.result().has_value()}};
        if (auto end = env.result()) {
            result["black_result"] = end->black_result;
            result["black_margin"] = end->black_margin.value();
        }
        return result;
    }
    if (name == "value_probe") {
        return {{"rows",value_probe(trainer_.model(),game_from_row(args.at("game")),settings_.training.mini_batch_size)}};
    }
    if (name == "search_probe") {
        const auto& options = request_selfplay(args);
        if (collection_) throw std::logic_error("selfplay already active");
        if (!args.at("prefixes").is_array()) throw std::invalid_argument("expected an array of probe histories");
        std::vector<GoEnv> roots;
        for (const auto& history : args.at("prefixes"))
            roots.push_back(probe_position(options.rules,history));
        int games = static_cast<int>(roots.size());
        if (!games) throw std::invalid_argument("empty probe");
        auto seed = settings_.selfplay_seed;
        std::mt19937_64 seeds(seed);
        trainer_.stage_optimizer_cpu();
        auto& model = trainer_.model();
        if (model.device().is_cuda()) at::accelerator::resetPeakStats(model.device().index());
        collection_ = std::make_unique<SelfPlay>(model,options,games,step(),0,seeds,std::move(roots));
        try {
            while (collection_->completed() < games) collection_->advance({});
            return end_selfplay();
        } catch (...) {
            collection_.reset();
            throw;
        }
    }
    if (name == "status") {
        constexpr std::array locations{"fresh","device","cpu","disk","weights_only","failed_update"};
        const bool details = args.contains("include_games") && field<bool>(args, "include_games");
        return {{"task",task},{"board_size",settings_.default_size.side()},
                {"model_step",step()},{"pool",pool_fields(pool_status())},
                {"pools",pool_states(details)},
                {"optimizer_location",locations.at(static_cast<size_t>(trainer_.optimizer_location()))},
                {"model_version",version()},{"pool_allocated",pools_.has_value()},
                {"min_policy_visits",settings_.training.min_policy_visits},
                {"last_checkpoint", last_checkpoint()}, {"last_save_error", last_save_error_}};
    }
    if (name == "list_games") {
        auto ids = Json::array();
        if (collection_) for (auto id : collection_->active_ids()) ids.push_back("g"+std::to_string(id));
        return {{"local_game_ids",std::move(ids)}};
    }
    if (name == "add_games") {
        std::optional<BoardSize> expected;
        if (args.contains("board_size")) expected = read_board_size(args);
        const auto& games = args.at("games");
        Json reply;
        if (pools_) {
            reply = import_games(*pools_, games, expected);
        } else {
            // 整条请求非法时，连首次分配状态也保持不变。
            ReplayPools initial(settings_.pools);
            reply = import_games(initial, games, expected);
            pools_.emplace(std::move(initial));
        }
        reply["status"] = pool_fields(pool_status());
        reply["pools"] = pool_states(false);
        return reply;
    }
    if (name == "unload_replay_buffer") {
        pools_.reset();
        return pool_fields(pool_status());
    }
    if (name == "load_checkpoint") {
        auto mode = args.value("mode", std::string("resume"));
        if (mode != "weights" && mode != "resume") throw std::invalid_argument("mode must be weights or resume");
        auto path = fs::weakly_canonical(root_ / field<std::string>(args, "path"));
        if (settings_.origin.experiment != "-" && path.parent_path() != root_ / "checkpoints" &&
            path.parent_path() != root_ / "weights") throw std::invalid_argument("checkpoint outside experiment");
        auto info = trainer_.load_checkpoint(path.lexically_normal(), mode == "weights" ? LoadMode::Weights : LoadMode::Resume,
                                             args.value("snapshot_id",std::string{}));
        current_ = mode == "resume" ? std::optional(info) : std::nullopt;
        auto result = checkpoint_fields(info);
        result["mode"] = mode;
        return result;
    }
    try {
        if (name == "save" || name == "save_and_quit") return save(name == "save_and_quit");
        if (name == "unload_optimizer") return unload_optimizer(args);
    } catch (const CheckpointSaveError& e) {
        last_save_error_ = {{"code", "save_failed"}, {"message", e.what()}, {"last_checkpoint", last_checkpoint()}};
        throw;
    }
    throw std::invalid_argument("unknown command: " + name);
}

}  // namespace xiaqi::engine
