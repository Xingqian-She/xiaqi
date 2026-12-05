#include "go_env/go_env.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace xiaqi {
namespace {

Player opponent(Player player) {
    return player == Player::Black ? Player::White : Player::Black;
}

const std::vector<ActionId>& neighbors(ActionId point) {
    static const auto table = [] {
        constexpr std::pair<int, int> steps[] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        std::array<std::vector<ActionId>, kBoardPoints> adjacent;
        for (ActionId p = 0; p < kBoardPoints; ++p) {
            for (auto [dr, dc] : steps) {
                if (auto neighbor = action_id(p / kBoardSize + dr, p % kBoardSize + dc)) {
                    adjacent[p].push_back(*neighbor);
                }
            }
        }
        return adjacent;
    }();
    return table[point];
}

struct Region {
    std::vector<ActionId> points;
    bool touches_empty = false;
    bool touches_black = false;
    bool touches_white = false;
};

// 棋块和空区共用四连通遍历。visited 只标记与起点同色（或同为空点）的成员。
Region collect_region(const Board& board, ActionId start, std::bitset<kBoardPoints>& visited) {
    Region region;
    region.points.push_back(start);
    visited.set(start);
    for (std::size_t i = 0; i < region.points.size(); ++i) {
        for (ActionId neighbor : neighbors(region.points[i])) {
            const auto cell = board[neighbor];
            if (cell == board[start]) {
                if (!visited.test(neighbor)) {
                    visited.set(neighbor);
                    region.points.push_back(neighbor);
                }
            } else if (!cell) {
                region.touches_empty = true;
            } else if (*cell == Player::Black) {
                region.touches_black = true;
            } else {
                region.touches_white = true;
            }
        }
    }
    return region;
}

void capture_adjacent_groups(Board& board, ActionId played_point, Player enemy) {
    std::bitset<kBoardPoints> checked_enemy_stones;
    for (ActionId neighbor : neighbors(played_point)) {
        if (board[neighbor] != enemy || checked_enemy_stones.test(neighbor)) {
            continue;
        }
        const auto group = collect_region(board, neighbor, checked_enemy_stones);
        if (group.touches_empty) {
            continue;
        }
        for (ActionId captured : group.points) {
            board[captured].reset();
        }
    }
}

GameResult score_area(const Board& board, double komi, EndReason reason) {
    int black_area = 0;
    int white_area = 0;
    std::bitset<kBoardPoints> visited;
    for (ActionId point = 0; point < kBoardPoints; ++point) {
        if (board[point] == Player::Black) {
            ++black_area;
        } else if (board[point] == Player::White) {
            ++white_area;
        } else if (!visited.test(point)) {
            const auto empty = collect_region(board, point, visited);
            const int size = static_cast<int>(empty.points.size());
            if (empty.touches_black && !empty.touches_white) {
                black_area += size;
            } else if (empty.touches_white && !empty.touches_black) {
                white_area += size;
            }
        }
    }
    const double margin = black_area - white_area - komi;
    int black_result = 0;
    if (margin > 0) {
        black_result = 1;
    } else if (margin < 0) {
        black_result = -1;
    }
    return {reason, black_result, margin};
}

}  // namespace

GoEnv::GoEnv(GoRules rules) : rules_(rules) {
    if (!std::isfinite(rules.komi) || rules.max_moves <= 0) {
        throw std::invalid_argument("GoRules requires finite komi and a positive move limit");
    }
}

std::optional<Board> GoEnv::trial_board(ActionId action) const {
    if (result_ || action < 0 || action >= kActionCount) {
        return std::nullopt;
    }
    if (action == kPass) {
        return board();
    }
    if (board()[action]) {
        return std::nullopt;
    }

    Board next = board();
    next[action] = to_play_;
    capture_adjacent_groups(next, action, opponent(to_play_));

    // 提子腾出的交叉点可以成为己方的气。
    std::bitset<kBoardPoints> visited_own_stones;
    const auto own_group = collect_region(next, action, visited_own_stones);
    if (!own_group.touches_empty) {
        return std::nullopt;
    }
    if (std::ranges::find(history_, next) != history_.end()) {
        return std::nullopt;
    }
    return next;
}

bool GoEnv::is_legal(ActionId action) const {
    return trial_board(action).has_value();
}

std::vector<ActionId> GoEnv::legal_actions() const {
    std::vector<ActionId> legal;
    for (ActionId action = 0; action < kActionCount; ++action) {
        if (is_legal(action)) {
            legal.push_back(action);
        }
    }
    return legal;
}

bool GoEnv::play(ActionId action) {
    const auto next = trial_board(action);
    if (!next) {
        return false;
    }

    const bool is_pass = action == kPass;
    std::optional<GameResult> next_result;
    if (last_was_pass_ && is_pass) {
        next_result = score_area(*next, rules_.komi, EndReason::TwoPasses);
    } else if (move_count() + 1 == rules_.max_moves) {
        next_result = score_area(*next, rules_.komi, EndReason::MoveLimit);
    }

    history_.push_back(*next);
    to_play_ = opponent(to_play_);
    last_was_pass_ = is_pass;
    result_ = next_result;
    return true;
}

bool GoEnv::resign() {
    if (result_) {
        return false;
    }
    result_ = GameResult{EndReason::Resignation, to_play_ == Player::Black ? -1 : 1, std::nullopt};
    return true;
}

}  // namespace xiaqi
