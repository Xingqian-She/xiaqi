#include "go_observation/root_observation.h"

#include <algorithm>
#include <stdexcept>

namespace xiaqi {

torch::Tensor root_observation(const GoEnv& env) {
    return root_observation(env.board_history(), env.to_play());
}

torch::Tensor root_observation(std::span<const Board> history, Player current, BoardSymmetry symmetry) {
    if (history.empty()) {
        throw std::invalid_argument("root_observation requires at least the current board");
    }
    const auto& mapping = action_permutation(symmetry);
    auto observation = torch::zeros({kObservationChannels, kBoardSize, kBoardSize},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    auto planes = observation.accessor<float, 3>();
    const int frame_count = static_cast<int>(std::min(history.size(), std::size_t{kObservationFrames}));

    for (int age = 0; age < frame_count; ++age) {
        const Board& board = history[history.size() - 1 - age];
        for (ActionId point = 0; point < kBoardPoints; ++point) {
            if (const auto stone = board[point]) {
                const int channel = 2 * age + (*stone == current ? 0 : 1);
                const auto destination = mapping[point];
                planes[channel][destination / kBoardSize][destination % kBoardSize] = 1.0f;
            }
        }
    }
    const int turn_channel = 2 * kObservationFrames + (current == Player::Black ? 0 : 1);
    observation[turn_channel].fill_(1.0f);
    return observation;
}

}  // namespace xiaqi
