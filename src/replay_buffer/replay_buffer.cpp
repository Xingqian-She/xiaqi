#include "replay_buffer/replay_buffer.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace xiaqi {
namespace {

// 从 [0, population) 做部分 Fisher–Yates 洗牌，只存发生置换的槽位。
std::vector<std::int64_t> draw_offsets(std::int64_t population, std::int64_t count, std::mt19937_64& rng) {
    std::unordered_map<std::int64_t, std::int64_t> replacements;
    const auto value_at = [&](std::int64_t slot) {
        const auto it = replacements.find(slot);
        return it == replacements.end() ? slot : it->second;
    };
    std::vector<std::int64_t> offsets;
    offsets.reserve(count);
    for (std::int64_t draw = 0; draw < count; ++draw) {
        const auto last = population - 1 - draw;
        const auto slot = std::uniform_int_distribution<std::int64_t>(0, last)(rng);
        offsets.push_back(value_at(slot));
        replacements.insert_or_assign(slot, value_at(last));
    }
    return offsets;
}

torch::Tensor stack_rows(const std::vector<TrainingWindow>& windows, torch::Tensor TrainingWindow::*field) {
    std::vector<torch::Tensor> rows;
    rows.reserve(windows.size());
    for (const auto& window : windows) {
        rows.push_back(window.*field);
    }
    return torch::stack(rows);
}

}  // namespace

ReplayBuffer::ReplayBuffer(BoardSize size, ReplayBufferConfig config) : size_(size), config_(config) {
    if (config.min_train_windows < 1 || config.min_train_windows > config.target_windows) {
        throw std::invalid_argument("require 1 <= min_train_windows <= target_windows");
    }
}

ReplayBufferStatus ReplayBuffer::status() const {
    return {games_.size(), window_count_, window_count_ >= config_.min_train_windows};
}

std::vector<RetainedGame> ReplayBuffer::retained_games() const {
    std::vector<RetainedGame> result;
    result.reserve(games_.size());
    for (const auto& [id, game] : games_) {
        result.push_back({id, static_cast<int>(game.moves().size())});
    }
    return result;
}

void ReplayBuffer::retain(GameId id, ReplayedGame game) {
    const auto count = static_cast<std::int64_t>(game.moves().size());
    const auto inserted = games_.emplace(id, std::move(game)).first;
    try {
        accepted_ids_.insert(id);
    } catch (...) {
        // 去重索引分配失败时撤回整盘，重试仍可正常导入。
        games_.erase(inserted);
        throw;
    }
    window_count_ += count;
    while (!games_.empty()) {
        const auto oldest = games_.begin();
        const auto remaining = window_count_ - static_cast<std::int64_t>(oldest->second.moves().size());
        if (remaining < config_.target_windows) {
            break;
        }
        games_.erase(oldest);
        window_count_ = remaining;
    }
}

AddGamesResult ReplayBuffer::add_games(std::span<const GameRecord> records) {
    AddGamesResult result;
    for (const auto& record : records) {
        add_game(record, result);
    }
    result.status = status();
    return result;
}

void ReplayBuffer::add_game(const GameRecord& record, ImportReport& report) {
    if (record.rules.board_size != size_) {
        report.rejected.push_back({record.game_id, "board_size", std::nullopt,
            "expected " + std::to_string(size_.side()) + ", got " + std::to_string(record.rules.board_size.side())});
        return;
    }
    if (has_accepted(record.game_id)) {
        report.duplicates.push_back(record.game_id);
        return;
    }
    try {
        retain(record.game_id, replay_game(record));
        report.accepted.push_back(record.game_id);
    } catch (const RecordError& error) {
        report.rejected.push_back({record.game_id, error.field, error.line, error.what()});
    }
}

ReplayPools::ReplayPools(std::span<const ReplayPoolSpec> specs) {
    if (specs.empty()) throw std::invalid_argument("pools must not be empty");
    for (const auto& [size, config] : specs) {
        if (!pools_.try_emplace(size.side(), size, config).second) {
            throw std::invalid_argument("duplicate pool board_size: " + std::to_string(size.side()));
        }
    }
}

const ReplayBuffer& ReplayPools::at(BoardSize size) const {
    const auto it = pools_.find(size.side());
    if (it == pools_.end()) {
        throw std::invalid_argument("unconfigured pool board_size: " + std::to_string(size.side()));
    }
    return it->second;
}

void ReplayPools::add_game(const GameRecord& record, ImportReport& report) {
    const int side = record.rules.board_size.side();
    const auto target = pools_.find(side);
    if (target == pools_.end()) {
        report.rejected.push_back({record.game_id, "board_size", std::nullopt,
                                   "unconfigured pool board_size: " + std::to_string(side)});
        return;
    }
    // 最多六个池，复用每池已接收过的 ID，避免另建一份需要同步的全局索引。
    for (const auto& [other, pool] : pools_) {
        if (other != side && pool.has_accepted(record.game_id)) {
            report.rejected.push_back({record.game_id, "board_size", std::nullopt,
                "game_id already accepted for " + std::to_string(other) + ", got " + std::to_string(side)});
            return;
        }
    }
    target->second.add_game(record, report);
}

TrainingBatch ReplayBuffer::sample_batch(std::int64_t B, int K, std::mt19937_64& rng,
                                         BatchSamplingOptions options) const {
    if (!status().ready) {
        throw std::logic_error("not enough training window starts");
    }
    if (B < 1 || B > window_count_ || K < 0) {
        throw std::invalid_argument("require 1 <= B <= window_count and K >= 0");
    }
    if (options.min_policy_visits < 1) {
        throw std::invalid_argument("min_policy_visits must be positive");
    }

    struct GameRange {
        std::int64_t end;  // 全池起点按 game_id 排列，此盘最后一个起点的后一位。
        GameId id;
        const ReplayedGame* game;
    };
    std::vector<GameRange> ranges;
    ranges.reserve(games_.size());
    std::int64_t end = 0;
    for (const auto& [id, game] : games_) {
        end += static_cast<std::int64_t>(game.moves().size());
        ranges.push_back({end, id, &game});
    }

    std::vector<WindowStart> starts;
    std::vector<TrainingWindow> windows;
    std::vector<std::int64_t> lengths;
    std::vector<BoardSymmetry> symmetries;
    starts.reserve(B);
    windows.reserve(B);
    lengths.reserve(B);
    symmetries.reserve(B);
    std::uniform_int_distribution<std::size_t> draw_symmetry(0, kBoardSymmetries.size() - 1);
    for (const auto offset : draw_offsets(window_count_, B, rng)) {
        const auto range = std::ranges::upper_bound(ranges, offset, {}, &GameRange::end);
        const auto begin = range == ranges.begin() ? 0 : std::prev(range)->end;
        const int t = static_cast<int>(offset - begin);
        const TrainingWindowOptions window_options{
            .symmetry = options.augment_symmetries ? kBoardSymmetries[draw_symmetry(rng)] : BoardSymmetry::Identity,
            .min_policy_visits = options.min_policy_visits,
        };
        starts.push_back({range->id, t});
        symmetries.push_back(window_options.symmetry);
        windows.push_back(make_training_window(*range->game, t, K, window_options));
        lengths.push_back(windows.back().action_length);
    }
    return {
        .board_size = size_,
        .starts = std::move(starts),
        .root_observation = stack_rows(windows, &TrainingWindow::root_observation),
        .actions = stack_rows(windows, &TrainingWindow::actions),
        .action_lengths = torch::tensor(lengths, torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64)),
        .policy_target = stack_rows(windows, &TrainingWindow::policy_target),
        .value_target = stack_rows(windows, &TrainingWindow::value_target),
        .policy_mask = stack_rows(windows, &TrainingWindow::policy_mask),
        .value_mask = stack_rows(windows, &TrainingWindow::value_mask),
        .symmetries = std::move(symmetries),
    };
}

}  // namespace xiaqi
