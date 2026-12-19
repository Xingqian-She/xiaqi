#pragma once

#include "game_record/game_record.h"
#include <nlohmann/json.hpp>
#include <utility>

namespace xiaqi::engine {

using Json = nlohmann::json;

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

/// 同步读取配置、请求或棋谱中的整数 board_size。缺失、类型错误或边长不支持时抛 FieldError。
BoardSize read_board_size(const Json& row);

/// 返回棋谱协议中的终局原因字符串。视图可在程序生命周期内并发读取，未知枚举抛 FieldError。
std::string_view end_reason_name(EndReason reason);

/// 解码一盘已提交的 games 行，board_size 和实际 max_moves 均须提供。
/// 字段缺失、类型不符或尺寸不支持时抛 FieldError。棋局语义由 replay_game 校验。
GameRecord game_from_row(const Json& row);

}  // namespace xiaqi::engine
