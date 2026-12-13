#include "training_window/training_window.h"

#include "go_observation/root_observation.h"

#include <algorithm>
#include <stdexcept>

namespace xiaqi {

TrainingWindow make_training_window(const ReplayedGame& game, int t, int K, TrainingWindowOptions options) {
    const auto moves = game.moves();
    const int move_count = static_cast<int>(moves.size());
    if (t < 0 || t >= move_count) {
        throw std::out_of_range("training root must precede a played move");
    }
    if (K < 0) {
        throw std::invalid_argument("unroll depth must be nonnegative");
    }
    if (options.min_policy_visits < 1) {
        throw std::invalid_argument("min_policy_visits must be positive");
    }
    const auto& mapping = action_permutation(options.symmetry);
    const auto turns = game.to_play_history();
    const auto root = game.board_history().first(t + 1);
    const auto depths = static_cast<std::int64_t>(K) + 1;
    const auto cpu = torch::TensorOptions().device(torch::kCPU);
    TrainingWindow window{
        .root_observation = root_observation(root, turns[t], options.symmetry),
        .actions = torch::zeros({K}, cpu.dtype(torch::kInt64)),
        .action_length = std::min(K, move_count - t),
        .policy_target = torch::zeros({depths, kActionCount}, cpu.dtype(torch::kFloat32)),
        .value_target = torch::zeros({depths}, cpu.dtype(torch::kFloat32)),
        .policy_mask = torch::zeros({depths}, cpu.dtype(torch::kBool)),
        .value_mask = torch::zeros({depths}, cpu.dtype(torch::kBool)),
        .score_target = torch::zeros({depths}, cpu.dtype(torch::kFloat64)),
        .score_offset = torch::zeros({depths}, cpu.dtype(torch::kFloat64)),
        .score_mask = torch::zeros({depths}, cpu.dtype(torch::kBool)),
    };

    auto actions = window.actions.accessor<std::int64_t, 1>();
    auto policies = window.policy_target.accessor<float, 2>();
    auto values = window.value_target.accessor<float, 1>();
    auto policy_mask = window.policy_mask.accessor<bool, 1>();
    auto value_mask = window.value_mask.accessor<bool, 1>();
    auto offsets = window.score_offset.accessor<double, 1>();
    auto scores = window.score_target.accessor<double, 1>();
    auto score_mask = window.score_mask.accessor<bool, 1>();
    const auto result = game.result();
    for (std::int64_t depth = 0; depth <= window.action_length; ++depth) {
        const auto position = t + depth;
        const int perspective = turns[position] == Player::Black ? 1 : -1;
        value_mask[depth] = true;
        values[depth] = perspective * result.black_result;
        if (result.black_margin.has_value()) {
            score_mask[depth] = true;
            offsets[depth] = -perspective * game.rules().komi;
            scores[depth] = perspective * result.black_margin.value();
        }
        if (depth < window.action_length) {
            actions[depth] = mapping[moves[position].action];
        }
        if (position == move_count) {
            continue;
        }
        const auto& visits = moves[position].visits;
        std::int64_t total = 0;  // 最多 82 个 uint32_t 计数。
        for (auto visit : visits) {
            total += visit.count;
        }
        if (total < options.min_policy_visits) {
            continue;
        }
        for (auto visit : visits) {
            policies[depth][mapping[visit.action]] = static_cast<float>(static_cast<double>(visit.count) / total);
        }
        policy_mask[depth] = true;
    }
    return window;
}

}  // namespace xiaqi
