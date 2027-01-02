#include "engine/server.h"
#include "model/model.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>

// 仅测试目标在真实反传或指定采集批开始后等待输入线程确认退出请求。
int main(int argc, char** argv) {
    const char* update = std::getenv("XIAQI_TEST_PAUSE_STEP");
    const char* games = std::getenv("XIAQI_TEST_PAUSE_GAMES");
    const char* task = std::getenv("XIAQI_TEST_PAUSE_TASK");
    if (!update && !games) return xiaqi::engine::engine_main(argc, argv);
    const auto step = update ? std::stoll(update) : -1;
    const auto completed = games ? std::stoll(games) : -1;
    const auto target_task = task ? std::stoi(task) : 1;
    std::atomic<int> collections = 0;
    std::mutex mutex;
    std::condition_variable changed;
    bool quitting = false;
    auto pause = [&](const char* marker, int64_t position) {
        std::unique_lock lock(mutex);
        std::cerr << marker << " " << position << std::endl;
        if (!changed.wait_for(lock, std::chrono::seconds(30), [&] { return quitting; }))
            throw std::runtime_error("test timed out waiting for save_and_quit");
    };
    xiaqi::engine::ServerObserver observer;
    observer.before_update = [&](int64_t next, const xiaqi::PolicyValueModel& model) {
        if (next != step) return;
        model.named_parameters()["value.second.weight"].register_hook([&](const torch::Tensor&) {
            pause("backward_started", step);
        });
    };
    observer.before_inference = [&](int64_t finished) {
        if (collections == target_task && finished == completed) pause("inference_started", finished);
    };
    observer.queued = [&](const std::string& name) {
        if (name == "selfplay") ++collections;
        if (name == "save_and_quit" || name == "stop_task") {
            std::lock_guard lock(mutex);
            quitting = true;
            changed.notify_one();
        }
    };
    return xiaqi::engine::engine_main(argc, argv, observer);
}
