#include "engine/session.h"
#include <iomanip>
#include <sstream>

namespace xiaqi::engine {
namespace fs = std::filesystem;

Session::Session(fs::path root, const Settings& settings)
    : root_(fs::canonical(root)), settings_(settings),
      trainer_(settings.model, settings.device, settings.optimizer), rng_(settings.seed) {}

ReplayBufferStatus Session::pool_status() const {
    return pool_ ? pool_->status() : ReplayBufferStatus{};
}

bool Session::can_train() const {
    if (trainer_.optimizer_location() == OptimizerLocation::WeightsOnly) throw std::logic_error("training_state_required");
    if (trainer_.optimizer_location() == OptimizerLocation::FailedUpdate)
        throw std::logic_error("failed optimizer update requires checkpoint recovery");
    auto s = pool_status();
    return s.ready && s.window_count >= settings_.training.batch_size;
}

TrainMetrics Session::update() {
    auto metrics = trainer_.sample_and_train(*pool_, rng_, settings_.training);
    current_.reset();
    return metrics;
}

fs::path Session::save_path() const {
    std::ostringstream name;
    name << "step-" << std::setw(6) << std::setfill('0') << step() << ".pt";
    return root_ / "checkpoints" / name.str();
}

Json Session::checkpoint_fields(const CheckpointInfo& info) const {
    auto path = info.path.lexically_relative(root_);
    if (path.empty() || *path.begin() == "..") path = info.path;
    return {{"model_step", info.model_step}, {"path", path.generic_string()}};
}

Json Session::last_checkpoint() const {
    const auto& info = trainer_.last_checkpoint();
    return info ? checkpoint_fields(*info) : Json(nullptr);
}

Json Session::save(bool quitting) {
    if (quitting && trainer_.optimizer_location() == OptimizerLocation::WeightsOnly)
        return {{"model_step", step()}, {"saved", false}};
    if (quitting && current_ && trainer_.optimizer_location() != OptimizerLocation::FailedUpdate) {
        try {
            verify_checkpoint(*current_, settings_.model);
            auto result = checkpoint_fields(*current_);
            result["saved"] = false;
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
    if (name == "status") return {{"task", task}, {"model_step", step()}, {"pool", pool_fields(pool_status())},
                                  {"last_checkpoint", last_checkpoint()}, {"last_save_error", last_save_error_}};
    if (name == "list_games") return {{"local_game_ids", Json::array()}};
    if (name == "add_games") {
        if (!pool_) pool_.emplace(settings_.pool);
        return import_games(*pool_, args.at("games"));
    }
    if (name == "unload_replay_buffer") {
        pool_.reset();
        return pool_fields(pool_status());
    }
    if (name == "load_checkpoint") {
        auto mode = args.value("mode", std::string("resume"));
        if (mode != "weights" && mode != "resume") throw std::invalid_argument("mode must be weights or resume");
        auto path = root_ / field<std::string>(args, "path");
        auto info = trainer_.load_checkpoint(path.lexically_normal(), mode == "weights" ? LoadMode::Weights : LoadMode::Resume);
        current_ = mode == "resume" ? std::optional(info) : std::nullopt;
        return {{"mode", mode}, {"model_step", info.model_step}};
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
