#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace xiaqi { class PolicyValueModel; }

namespace xiaqi::engine {

/// 可选的联调观察点。before_update 在执行线程已决定启动该步后调用，模型仅同步借用；
/// queued 在输入线程接收命令后调用。观察者自行同步，不写协议 stdout。
struct ServerObserver {
    std::function<void(int64_t, const PolicyValueModel&)> before_update;
    std::function<void(int64_t)> before_inference;  ///< 已开始处理下一批时同步观察本任务已完局数。
    std::function<void(const std::string&)> queued;
};

/// Linux 子进程入口。参数为实验目录、配置 JSON；stdin/stdout 为 UTF-8 JSONL。
/// --check 配置 JSON [各训练阶段的 batches 数组组成的 JSON 数组] 仅校验配置和抽样约束，
/// 不加载模型或检查存量棋谱。未声明的池、重复尺寸、容量或分块非法均失败。
/// 成功退出返回 0，提前断管或启动失败返回非零；诊断走 stderr。
int engine_main(int argc, char** argv, const ServerObserver& observer = {});

}  // namespace xiaqi::engine
