#include "go_env/go_env.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace xiaqi {
namespace {

Player opponent(Player player) {
    return player == Player::Black ? Player::White : Player::Black;
}

struct Region {
    std::vector<ActionId> points;
    bool touches_empty = false;
    bool touches_black = false;
    bool touches_white = false;
};

// 棋块和空区共用四连通遍历。visited 只标记与起点同色（或同为空点）的成员。
Region collect_region(BoardSize size, const Board& board, ActionId start, std::vector<bool>& visited) {
    Region region;
    region.points.push_back(start);
    visited[start] = true;
    for (std::size_t i = 0; i < region.points.size(); ++i) {
        for (ActionId neighbor : size.neighbors(region.points[i])) {
            const auto cell = board[neighbor];
            if (cell == board[start]) {
                if (!visited[neighbor]) {
                    visited[neighbor] = true;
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

void capture_adjacent_groups(BoardSize size, Board& board, ActionId played_point, Player enemy) {
    std::vector<bool> checked_enemy_stones(size.points());
    for (ActionId neighbor : size.neighbors(played_point)) {
        if (board[neighbor] != enemy || checked_enemy_stones[neighbor]) {
            continue;
        }
        const auto group = collect_region(size, board, neighbor, checked_enemy_stones);
        if (group.touches_empty) {
            continue;
        }
        for (ActionId captured : group.points) {
            board[captured].reset();
        }
    }
}

GameResult score_area(const Board& board, GoRules rules, EndReason reason) {
    int black_area = 0;
    int white_area = 0;
    std::vector<bool> visited(rules.board_size.points());
    for (ActionId point = 0; point < rules.board_size.points(); ++point) {
        if (board[point] == Player::Black) {
            ++black_area;
        } else if (board[point] == Player::White) {
            ++white_area;
        } else if (!visited[point]) {
            const auto empty = collect_region(rules.board_size, board, point, visited);
            const int size = static_cast<int>(empty.points.size());
            if (empty.touches_black && !empty.touches_white) {
                black_area += size;
            } else if (empty.touches_white && !empty.touches_black) {
                white_area += size;
            }
        }
    }
    const double margin = black_area - white_area - rules.komi;
    int black_result = 0;
    if (margin > 0) {
        black_result = 1;
    } else if (margin < 0) {
        black_result = -1;
    }
    return {reason, black_result, margin};
}

}  // namespace

GoEnv::GoEnv(GoRules rules, BoardImpl impl) : rules_(rules), impl_(impl) {
    if (impl != BoardImpl::Reference && impl != BoardImpl::Fast)
        throw std::invalid_argument("invalid board implementation");
    if (!std::isfinite(rules.komi)) throw std::invalid_argument("komi must be finite");
    if (rules.max_moves <= 0) throw std::invalid_argument("max_moves must be positive");
    history_.emplace_back(board_size().points());
}

std::optional<Board> GoEnv::trial_board(ActionId action) const {
    if (result_ || !board_size().valid_action(action)) {
        return std::nullopt;
    }
    if (action == board_size().pass()) {
        return board();
    }
    if (board()[action]) {
        return std::nullopt;
    }

    Board next = board();
    next[action] = to_play_;
    capture_adjacent_groups(board_size(), next, action, opponent(to_play_));

    // 提子腾出的交叉点可以成为己方的气。
    std::vector<bool> visited_own_stones(board_size().points());
    const auto own_group = collect_region(board_size(), next, action, visited_own_stones);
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

std::vector<ActionId> GoEnv::legal_actions(LegalStats* stats) const {
    std::vector<ActionId> legal;
    if (result_) return legal;
    const auto size = board_size();
    legal.reserve(size.action_count());
    if (impl_ == BoardImpl::Reference) {
        if (stats) ++stats->reference;
        for (ActionId action = 0; action < size.action_count(); ++action) {
            if (is_legal(action)) legal.push_back(action);
        }
        return legal;
    }
    if (stats) ++stats->fast;
    const auto& occupied = ever_[static_cast<size_t>(to_play_)];
    const auto empty = [&](ActionId p) { return !board()[p]; };
    for (ActionId action = 0; action < size.points(); ++action) {
        if (!empty(action)) continue;
        if (stats) ++stats->empty_points;
        // 相邻空点保证落子有气。此方从未占过该点，任何历史盘面都不可能与落子后相同。
        if (!occupied[action] && std::ranges::any_of(size.neighbors(action),empty)) {
            if (stats) ++stats->shortcuts;
            legal.push_back(action);
        } else if (is_legal(action)) {
            legal.push_back(action);
        }
    }
    legal.push_back(size.pass());
    return legal;
}

bool GoEnv::play(ActionId action) {
    auto next = trial_board(action);
    if (!next) {
        return false;
    }

    const bool is_pass = action == board_size().pass();
    std::optional<GameResult> next_result;
    if (last_was_pass_ && is_pass) {
        next_result = score_area(*next, rules_, EndReason::TwoPasses);
    } else if (move_count() + 1 == rules_.max_moves) {
        next_result = score_area(*next, rules_, EndReason::MoveLimit);
    }

    history_.push_back(std::move(*next));
    if (impl_ == BoardImpl::Fast && !is_pass) ever_[static_cast<size_t>(to_play_)].set(action);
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
