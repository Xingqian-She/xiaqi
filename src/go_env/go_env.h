#pragma once

#include "go_env/go_action.h"

#include <bitset>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace xiaqi {

enum class Player : std::uint8_t { Black, White };

/// Reference 对每个空点完整试走。Fast 只跳过能直接证明合法的试走，实际落子和计分共用。
enum class BoardImpl { Reference, Fast };

/// 可选诊断，区分实际执行的枚举路径。候选数只计空点，不含停一手。
struct LegalStats {
    uint64_t reference = 0, fast = 0, empty_points = 0, shortcuts = 0;
};

/// 恰有 N² 个按 ActionId 排列的交叉点，nullopt 表示空点，不含 pass。
using Board = std::vector<std::optional<Player>>;

/// 构造时必须指定尺寸。省略上限时按该尺寸计算，显式上限始终优先。
struct GoRules {
    BoardSize board_size;
    double komi = 7.0;     ///< 加给白方的贴目，必须为有限值。
    int max_moves = 2 * board_size.points() + 1;  ///< 含 pass 的最大实走手数，必须为正数。
};

enum class EndReason { TwoPasses, MoveLimit, Resignation };

struct GameResult {
    EndReason reason;
    int black_result;                    ///< 黑胜 +1、和棋 0、白胜 -1。
    std::optional<double> black_margin;  ///< 黑面积减白面积再减贴目。认输时为空。

    /// 以 player 为己方，胜、和、负分别返回 +1、0、−1。计分与认输共用此约定。
    int outcome_for(Player player) const noexcept {
        return player == Player::Black ? black_result : -black_result;
    }
};

/// 一盘固定尺寸、禁止自杀、采用位置超级劫和面积计分的真实对局。
/// 每个实例拥有其全部棋盘历史。同时读写同一实例时，由调用方同步。
class GoEnv {
public:
    /// 建立空盘，黑先。非法贴目或手数上限抛出 std::invalid_argument。
    explicit GoEnv(GoRules rules, BoardImpl impl = BoardImpl::Reference);

    /// 复制后实现与整盘历史一起保留，不参与规则和棋谱身份。
    BoardImpl implementation() const { return impl_; }

    /// 本盘的动作编号、坐标、邻接与对称变换均按此尺寸解释。
    BoardSize board_size() const { return rules_.board_size; }

    /// 当前轮到的一方。每次成功 play 后换手，包括使棋局结束的一手。
    Player to_play() const { return to_play_; }

    /// 本盘固定规则的独立副本，含实际尺寸、贴目和生效的手数上限。
    GoRules rules() const { return rules_; }

    /// 实走次数，含 pass。初始局面对应 0。
    int move_count() const { return static_cast<int>(history_.size() - 1); }

    /// 借用当前盘面。引用及下方历史视图有效至下次成功 play、实例赋值或销毁。
    const Board& board() const { return history_.back(); }

    /// 按时间顺序借用初始空盘及每次成功 play 后的盘面，每次 pass 也占一帧。
    std::span<const Board> board_history() const { return history_; }

    /// 查询当前执子方的动作合法性。越界、占用、自杀、重复盘面或终局均返回 false。
    /// 对局进行中 pass 总是合法。查询不推进状态。
    bool is_legal(ActionId action) const;

    /// 按动作编号升序返回独立的合法动作列表。终局返回空列表。stats 非空时同步累加枚举计数。
    std::vector<ActionId> legal_actions(LegalStats* stats = nullptr) const;

    /// 为当前执子方实走一手。成功返回 true，更新棋盘、历史、执子方和终局信息。
    /// 非法动作或已终局时返回 false，保留调用前的完整状态。
    bool play(ActionId action);

    /// 当前执子方认输，对方获胜。只设置终局结果，实走手数、执子方和盘面历史沿用原值。
    /// 已终局时返回 false，否则返回 true。
    bool resign();

    /// 返回终局信息的副本，进行中的对局返回 nullopt。连停与上限同手触发时记为 TwoPasses。
    /// 面积计入盘上棋子和只接触该方棋子的四连通空区，混色和无邻子的空区为中立。
    std::optional<GameResult> result() const { return result_; }

private:
    std::optional<Board> trial_board(ActionId action) const;

    GoRules rules_;
    BoardImpl impl_;
    // 只用于快速判断。提子后标记仍在，不能用模型看得到的最近几帧代替。
    std::array<std::bitset<kBoardSides.back() * kBoardSides.back()>, 2> ever_{};
    Player to_play_ = Player::Black;
    std::vector<Board> history_;
    bool last_was_pass_ = false;
    std::optional<GameResult> result_;
};

}  // namespace xiaqi
