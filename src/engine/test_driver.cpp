#include "engine/server.h"
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>

// 仅测试目标注册真实的梯度 hook。在指定步反向传播中等待输入线程确认退出请求。
int main(int argc, char** argv) {
    const char* setting = std::getenv("XIAQI_TEST_PAUSE_STEP");
    if (!setting) return xiaqi::engine::engine_main(argc, argv);
    const auto step = std::stoll(setting);
    std::mutex mutex;
    std::condition_variable changed;
    bool quitting = false;
    xiaqi::engine::ServerObserver observer;
    observer.before_update = [&](int64_t next, const xiaqi::MuZeroModel& model) {
        if (next != step) return;
        model.named_parameters()["value.second.weight"].register_hook([&](const torch::Tensor&) {
            std::unique_lock lock(mutex);
            std::cerr << "backward_started " << step << std::endl;
            if (!changed.wait_for(lock, std::chrono::seconds(30), [&] { return quitting; }))
                throw std::runtime_error("test timed out waiting for save_and_quit");
        });
    };
    observer.queued = [&](const std::string& name) {
        if (name == "save_and_quit") {
            std::lock_guard lock(mutex);
            quitting = true;
            changed.notify_one();
        }
    };
    return xiaqi::engine::engine_main(argc, argv, observer);
}
