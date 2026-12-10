#pragma once

#include "training/trainer.h"
#include "selfplay/selfplay.h"
#include <nlohmann/json.hpp>
#include <utility>

namespace xiaqi::engine {

using Json = nlohmann::json;
struct Settings {
    ModelConfig model;
    AdamWSettings optimizer;
    StepOptions training;
    SelfPlayOptions selfplay;
    ReplayBufferConfig pool{};
    torch::Device device = torch::kCPU;
    int64_t seed = 0;
    int64_t selfplay_seed = 0;  ///< 只控制新盘的随机流，独立于模型初始化与训练采样。
};

/// 消息或启动配置的字段无法解码。name 可用于逐盘拒绝回执。
class FieldError : public std::invalid_argument {
public:
    FieldError(std::string key, const std::string& reason)
        : std::invalid_argument(key + ": " + reason), name(std::move(key)) {}
    std::string name;
};

/// 读取必填字段；整数须在 T 范围内。缺失或类型不匹配抛出带字段名的 FieldError。
template<typename T>
T field(const Json& object, const char* name) {
    auto it = object.find(name);
    if (it != object.end()) {
        if constexpr (std::is_same_v<T, bool>) {
            if (it->is_boolean()) return it->get<bool>();
        } else if constexpr (std::is_integral_v<T>) {
            if (it->is_number_unsigned()) {
                auto value = it->get<uint64_t>();
                if (std::in_range<T>(value)) return static_cast<T>(value);
            } else if (it->is_number_integer()) {
                auto value = it->get<int64_t>();
                if (std::in_range<T>(value)) return static_cast<T>(value);
            }
        } else if constexpr (std::is_floating_point_v<T>) {
            if (it->is_number()) return it->get<T>();
        } else {
            if (it->is_string()) return it->get<T>();
        }
    }
    throw FieldError(name, "missing field or incompatible JSON value");
}

/// 校验 engine/model/optimizer/training/pool 及可选 selfplay。策略门槛由采棋预算推导。
Settings read_settings(const Json& config);
/// 复制池状态或完整的训练指标到协议字段。指标中的深度从 ROOT 开始。
Json pool_fields(ReplayBufferStatus status);
Json metric_fields(const TrainMetrics& metrics);
/// game_finished 的字段，local_game_id 在本引擎内唯一，game 中没有数据库主键。
Json finished_fields(const FinishedGame& game);
/// 输入为已提交的行；结构错误带整型 ID 时逐盘拒绝。缺少整型 ID 时整条请求失败。
/// 复盘、整盘淘汰与 ID 去重由借用的池负责；返回各列表及最终留存状态。
Json import_games(ReplayBuffer& pool, const Json& games);

}  // namespace xiaqi::engine
