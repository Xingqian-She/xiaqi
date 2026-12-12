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

/// 解码一盘已提交的 games 行，字段缺失或类型不符抛 FieldError。语义由 replay_game 校验。
GameRecord game_from_row(const Json& row);

}  // namespace xiaqi::engine
