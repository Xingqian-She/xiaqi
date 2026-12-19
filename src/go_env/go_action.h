#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xiaqi {

using ActionId = int;

/// 项目棋盘取 9 到 19 的全部奇数，保证八对称的中心和模型空间原点落在同一个交叉点（天元）。
inline constexpr std::array kBoardSides{9, 11, 13, 15, 17, 19};

/// 按 GTP 棋盘方向顺时针旋转，Mirror 系列先左右镜像，再做相应旋转。
enum class BoardSymmetry {
    Identity, Rotate90, Rotate180, Rotate270,
    Mirror, MirrorRotate90, MirrorRotate180, MirrorRotate270
};

inline constexpr std::array kBoardSymmetries{
    BoardSymmetry::Identity, BoardSymmetry::Rotate90, BoardSymmetry::Rotate180, BoardSymmetry::Rotate270,
    BoardSymmetry::Mirror, BoardSymmetry::MirrorRotate90, BoardSymmetry::MirrorRotate180, BoardSymmetry::MirrorRotate270
};

/// 一盘棋的动作空间。构造只接受 kBoardSides 中的边长，否则抛 std::invalid_argument。
/// 各尺寸互相独立。下列视图在程序生命周期内有效，可并发只读。
class BoardSize {
public:
    explicit constexpr BoardSize(int side)
        : index_(std::ranges::find(kBoardSides, side) - kBoardSides.begin()) {
        if (index_ == kBoardSides.size()) {
            throw std::invalid_argument("board_size must be odd and between 9 and 19");
        }
    }
    constexpr bool operator==(const BoardSize&) const = default;
    constexpr int side() const { return kBoardSides[index_]; }
    constexpr int points() const { return side() * side(); }
    constexpr ActionId pass() const { return points(); }
    constexpr int action_count() const { return points() + 1; }
    constexpr bool valid_action(ActionId action) const { return action >= 0 && action < action_count(); }

    /// 返回 row * N + col。第 0 行对应 GTP 第 1 行，第 0 列是 A，越界返回 nullopt。
    std::optional<ActionId> action_id(int row, int col) const;
    /// 从 A 开始跳过 I 的 N 个大写列名。
    std::string_view columns() const;
    /// 解析完整落点或 pass，忽略 ASCII 大小写。越界、空白、前导零或多余字符返回 nullopt。
    std::optional<ActionId> parse_gtp_vertex(std::string_view vertex) const;
    /// 返回大写落点或小写 pass，越界返回 nullopt。
    std::optional<std::string> format_gtp_vertex(ActionId action) const;
    /// 返回交叉点的上下左右邻点。传入 pass 或越界编号抛 std::out_of_range。
    std::span<const ActionId> neighbors(ActionId point) const;
    /// 长度为 N²+1，按原动作查变换后的动作，天元和 pass 不动。Rotate90 把 A1 映到左上角，
    /// Mirror 把 A1 映到右下角。未知枚举值抛 std::out_of_range。
    std::span<const ActionId> action_permutation(BoardSymmetry symmetry) const;

private:
    std::size_t index_;
};

inline constexpr BoardSize kBoard9{9};

}  // namespace xiaqi
