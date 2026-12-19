#pragma once

#include "go_env/go_env.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace xiaqi {

using GameId = std::int64_t;
inline constexpr char kPositionalKoRule[] = "positional";

/// 一行 games。rules 同时保存 board_size、komi 和本盘实际 max_moves。
/// game_id 为正，model_step 非负。move_count 含 pass，black_result 按黑方视角。
struct GameRecord {
    GameId game_id = 0;
    std::int64_t model_step = 0;
    std::string ko_rule = kPositionalKoRule;
    GoRules rules;
    int move_count = 0;
    int black_result = 0;
    EndReason end_reason = EndReason::TwoPasses;
    std::string record_text;
};

struct RootVisit {
    ActionId action;
    std::uint32_t count;  ///< 落子前真实根边的原始正整数访问次数。
    bool operator==(const RootVisit&) const = default;
};

struct RecordedMove {
    ActionId action;
    std::vector<RootVisit> visits;  ///< 空表示缺少策略标签，每个候选最多出现一次。
    bool operator==(const RecordedMove&) const = default;
};

/// 棋谱输入错误。field 指出对局字段，正文错误的 line 从 1 开始。
/// what() 包含位置和原因，可直接用于导入回执。
struct RecordError : std::invalid_argument {
    RecordError(std::string_view field, std::string_view reason,
                std::optional<std::size_t> line = std::nullopt);
    std::string field;
    std::optional<std::size_t> line;
};

/// 按本盘尺寸读取实走 ID 及零个或多个“候选ID:次数”。ID 范围为 0–N²，含 pass。
/// 接受 LF、CRLF、可选末尾换行，空正文返回零手。结果拥有所有数据并保留候选顺序。
/// 空行、非法数字、越界、零次数或重复候选抛出带行号的 RecordError。
std::vector<RecordedMove> parse_record_text(BoardSize size, std::string_view text);

/// 同步读取逐手数据，按原始次数及候选顺序写出，单空格分隔，行间用 LF。
/// 零手写为空串。动作或访问数据不符合上述契约时抛出带行号的 RecordError。
std::string serialize_record_text(BoardSize size, std::span<const RecordedMove> moves);

}  // namespace xiaqi
