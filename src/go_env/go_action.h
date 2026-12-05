#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace xiaqi {

using ActionId = int;
inline constexpr int kBoardSize = 9;
inline constexpr int kBoardPoints = kBoardSize * kBoardSize;
inline constexpr ActionId kPass = kBoardPoints;
inline constexpr int kActionCount = kBoardPoints + 1;

/// 返回从零开始的 row * 9 + col，任一坐标越界时返回 nullopt。
/// row=0 是 GTP 第 1 行，col=0 是 A 列。
std::optional<ActionId> action_id(int row, int col);

/// 解析一个完整的 GTP 顶点 A1–J9（跳过 I）或 pass，忽略 ASCII 字母大小写。
/// 无效顶点、空白或多余字符返回 nullopt。
std::optional<ActionId> parse_gtp_vertex(std::string_view vertex);

/// 将 0–80 写为大写落点，81 写为小写 pass，其他编号返回 nullopt。
std::optional<std::string> format_gtp_vertex(ActionId action);

}  // namespace xiaqi
