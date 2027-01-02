#include "engine/server.h"
#include "engine/protocol.h"
#include "engine/session.h"
#include <ATen/Context.h>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <poll.h>
#include <sys/eventfd.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <variant>

namespace xiaqi::engine {
namespace {

Json failure(std::string code, std::string message) {
    return {{"ok", false}, {"error", {{"code", std::move(code)}, {"message", std::move(message)}}}};
}

struct Disconnected {};
struct AdvanceTask {};
using Next = std::variant<Disconnected, AdvanceTask, Json>;

// take() 在同一把锁下选择处理待办命令或开始一个完整更新。
// eventfd 使正常退出也能立即回收仍在等 stdin 的线程。
class Channel {
public:
    explicit Channel(const ServerObserver& observer) : observer_(observer) {
        stop_fd_ = ::eventfd(0, EFD_CLOEXEC);
        if (stop_fd_ < 0) throw std::system_error(errno, std::generic_category(), "eventfd");
        reader_ = std::thread([this] { read_input(); });
    }
    ~Channel() {
        uint64_t wake = 1;
        while (::write(stop_fd_, &wake, sizeof(wake)) < 0 && errno == EINTR) {}
        reader_.join();
        ::close(stop_fd_);
    }

    void send(const Json& id, Json message) {
        message["request_id"] = id;
        std::lock_guard lock(output_mutex_);
        std::cout << message.dump() << '\n' << std::flush;
    }

    // 先排空已经收到的命令。空闲时阻塞，有任务时只在管道仍连接且无命令时推进。
    Next take(bool active) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return closed_ || !queue_.empty() || active; });
        if (queue_.empty()) {
            if (closed_) return Disconnected{};
            return AdvanceTask{};
        }
        Json next = std::move(queue_.front());
        queue_.pop_front();
        return next;
    }

    void finished(const std::string& name) {
        std::lock_guard lock(mutex_);
        if (name == "train" || name == "selfplay") active_.clear();
        if (name == "save_and_quit") quitting_ = false;
    }
private:
    void submit(std::string_view line) {
        Json id = nullptr;
        try {
            auto request = Json::parse(line);
            auto key = field<std::string>(request, "request_id");
            if (key.empty()) throw std::invalid_argument("request_id must be nonempty");
            if (!ids_.insert(key).second) throw std::invalid_argument("duplicate request_id: " + key);
            id = key;
            auto name = field<std::string>(request, "command");
            {
                std::lock_guard lock(mutex_);
                bool control = name == "status" || name == "save" || name == "save_and_quit" ||
                               name == "list_games" || name == "stop_task" ||
                               (name == "export_weights" && active_ == "selfplay");
                if (quitting_ || (!active_.empty() && !control)) {
                    send(id, failure("busy", "an engine task is active"));
                    return;
                }
                queue_.push_back(std::move(request));
                if (name == "train" || name == "selfplay") active_ = name;
                if (name == "save_and_quit") quitting_ = true;
            }
            if (observer_.queued) observer_.queued(name);
            changed_.notify_one();
        } catch (const std::exception& e) {
            send(id, failure("invalid_request", e.what()));
        }
    }

    void read_input() {
        pollfd fds[]{{STDIN_FILENO, POLLIN, 0}, {stop_fd_, POLLIN, 0}};
        std::string pending;
        char bytes[8192];
        for (;;) {
            int rc = ::poll(fds, 2, -1);
            if (rc < 0 && errno == EINTR) continue;
            if (rc < 0 || fds[1].revents) break;
            auto count = ::read(STDIN_FILENO, bytes, sizeof(bytes));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) {
                if (!pending.empty()) submit(pending);
                break;
            }
            size_t scan = pending.size();
            pending.append(bytes, count);
            size_t start = 0, end;
            while ((end = pending.find('\n', scan)) != std::string::npos) {
                submit(std::string_view(pending).substr(start, end - start));
                start = end + 1;
                scan = start;
            }
            pending.erase(0, start);
        }
        std::lock_guard lock(mutex_);
        closed_ = true;
        changed_.notify_one();
    }
    const ServerObserver& observer_;
    std::mutex mutex_, output_mutex_;
    std::condition_variable changed_;
    std::deque<Json> queue_;
    std::unordered_set<std::string> ids_;
    std::string active_;
    bool quitting_ = false, closed_ = false;
    int stop_fd_;
    std::thread reader_;
};

struct Job {
    Json id;
    std::string name;
    int64_t requested = 0, completed = 0;
    TrainingProgress progress;
    std::vector<PoolBatch> batches;
};

Json engine_error(const std::exception& e, const Session& session) {
    if (dynamic_cast<const CheckpointSaveError*>(&e)) {
        auto error = failure("save_failed", e.what());
        error["error"]["last_checkpoint"] = session.last_checkpoint();
        return error;
    }
    if (dynamic_cast<const TrainingStateRequired*>(&e)) return failure("training_state_required", e.what());
    if (dynamic_cast<const std::invalid_argument*>(&e) || dynamic_cast<const Json::exception*>(&e))
        return failure("invalid_request", e.what());
    return failure("engine_error", e.what());
}

int serve(Session& session, const ServerObserver& observer) {
    Channel channel(observer);
    std::optional<Job> job;
    auto finish = [&](Json reply) {
        if (job->name == "selfplay") reply["result"] = session.end_selfplay();
        else {
            reply["result"]["completed_steps"] = job->completed;
            reply["result"]["model_step"] = session.step();
        }
        channel.finished(job->name);
        channel.send(job->id, std::move(reply));
        job.reset();
    };
    for (;;) {
        auto next = channel.take(job.has_value());
        if (std::holds_alternative<Disconnected>(next)) return 1;
        if (std::holds_alternative<AdvanceTask>(next)) {
            try {
                if (job->name == "train") {
                    if (observer.before_update) observer.before_update(session.step() + 1, session.model());
                    auto event = metric_fields(session.update(job->batches, job->progress));
                    event["model_version"] = session.version();
                    ++job->completed;
                    event["event"] = "train_metrics";
                    channel.send(job->id,std::move(event));
                } else {
                    if (observer.before_inference) observer.before_inference(job->completed);
                    session.advance_selfplay([&](const FinishedGame& game) {
                        auto event = finished_fields(game);
                        event["opening_index"] = session.opening(game.local_id);
                        event["model_version"] = session.version();
                        channel.send(job->id,std::move(event));
                        ++job->completed;
                    });
                }
                if (job->completed == job->requested) finish({{"ok", true}});
            } catch (const std::exception& e) {
                finish(engine_error(e, session));
            }
            continue;
        }
        const auto& request = std::get<Json>(next);
        auto name = request.at("command").get<std::string>();
        const auto& id = request.at("request_id");
        try {
            if (name == "train") {
                job = Job{id,name};
                job->batches = session.training_plan(request);
                job->requested = field<int64_t>(request, "steps");
                if (job->requested < 1) throw std::invalid_argument("steps must be positive");
                job->progress = session.progress();
                if (request.contains("progress")) {
                    const auto& p = request.at("progress");
                    job->progress = {field<int64_t>(p,"game_id"),field<int64_t>(p,"plan_steps")};
                    if (p.size() != 2 || job->requested != 1)
                        throw std::invalid_argument("invalid training progress");
                    validate_progress(session.progress(), job->progress);
                }
                auto deficits = session.deficits(job->batches);
                if (!deficits.empty()) {
                    Json reply{{"ok", true}};
                    if (request.contains("batches")) {
                        auto& missing = reply["result"]["deficits"];
                        for (const auto& [size, available, required] : deficits)
                            missing.push_back({{"board_size", size.side()}, {"window_count", available},
                                               {"required_windows", required}, {"missing_windows", required - available}});
                    } else {
                        reply["result"]["pool"] = pool_fields(session.pool_status());
                    }
                    finish(std::move(reply));
                }
                continue;
            }
            if (name == "selfplay") {
                job = Job{id,name};
                int games = field<int>(request,"games");
                const bool report = request.contains("report_cache") && field<bool>(request,"report_cache");
                const auto cache = session.begin_selfplay(games,request);
                job->requested = games;
                if (report)
                    channel.send(id, {{"event","encoder_cache"},{"encoder_cache",encoder_budget_fields(cache)}});
                continue;
            }
            if ((name == "save_and_quit" || name == "stop_task") && job)
                finish(failure("interrupted", "任务在安全边界提前结束"));
            if (name == "stop_task") {
                channel.send(id, {{"ok",true},{"result",{{"model_step",session.step()}}}});
                continue;
            }
            auto result = session.command(name, request, job ? Json(job->name) : Json(nullptr));
            channel.send(id, {{"ok", true}, {"result", std::move(result)}});
            if (name == "save_and_quit") return 0;
        } catch (const std::exception& e) {
            auto error = engine_error(e, session);
            if (name == "train" || name == "selfplay") finish(std::move(error));
            else {
                channel.finished(name);
                channel.send(id, std::move(error));
            }
        }
    }
}

}  // namespace

int engine_main(int argc, char** argv, const ServerObserver& observer) {
    try {
        const bool checking = argc >= 2 && std::string_view(argv[1]) == "--check";
        if (argc != 3 && !(checking && argc == 4))
            throw std::invalid_argument("usage: xiaqi_engine EXPERIMENT_DIR SETTINGS_JSON or --check SETTINGS_JSON [TRAIN_BATCHES_JSON]");
        auto settings = read_settings(Json::parse(argv[2]));
        if (checking) {
            if (argc == 4) {
                const auto stages = Json::parse(argv[3]);
                if (!stages.is_array() || stages.empty()) throw std::invalid_argument("expected training stages");
                const ReplayPools pools(settings.pools);
                for (const auto& stage : stages) {
                    const auto plan = read_batches(stage, settings);
                    training_deficits(pools, plan);
                }
            }
            std::cout << effective_settings(settings) << '\n';
            return 0;
        }
        at::manual_seed(settings.seed);
        Session session(argv[1], settings);
        return serve(session, observer);
    } catch (const std::exception& e) {
        std::cerr << "xiaqi_engine: " << e.what() << '\n';
        return 1;
    }
}

}  // namespace xiaqi::engine
