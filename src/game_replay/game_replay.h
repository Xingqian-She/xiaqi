#pragma once

#include "game_record/game_record.h"

#include <span>
#include <vector>

namespace xiaqi {

/// 通过整盘校验的对局。T 手对应 T 条实走记录、T+1 个盘面及执子方。
/// 所有视图按时间排列，由本对象持有，借用至对象被移动、赋值或销毁。可并发只读。
class ReplayedGame {
public:
    std::span<const RecordedMove> moves() const { return moves_; }
    std::span<const Board> board_history() const { return env_.board_history(); }
    std::span<const Player> to_play_history() const { return to_play_; }
    /// 历史、实走和候选共同使用的棋盘尺寸。
    BoardSize board_size() const { return env_.board_size(); }
    /// 复盘所用规则，含棋谱中的实际贴目与手数上限。
    GoRules rules() const { return env_.rules(); }
    GameResult result() const { return env_.result().value(); }

private:
    friend ReplayedGame replay_game(const GameRecord&);
    ReplayedGame(GoEnv env, std::vector<RecordedMove> moves, std::vector<Player> to_play);

    GoEnv env_;
    std::vector<RecordedMove> moves_;
    std::vector<Player> to_play_;
};

/// 同步读取一行已提交的棋谱，按其 rules 从空盘黑先逐手复盘。仅支持位置超级劫。
/// 每手先核对根候选，再实走。认输由最后轮到的一方执行，终局原因、手数和胜负均须匹配。
/// 成功返回独立的完整对局。校验失败抛出 RecordError，正文错误附 1 起算的行号。
ReplayedGame replay_game(const GameRecord& record);

}  // namespace xiaqi
