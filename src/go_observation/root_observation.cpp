#include "go_observation/root_observation.h"

#include <algorithm>
#include <stdexcept>

namespace xiaqi {

torch::Tensor root_observation(const GoEnv& env) {
    return root_observation(env.board_size(), env.board_history(), env.to_play());
}

torch::Tensor root_observation(BoardSize size, std::span<const Board> history, Player current, BoardSymmetry symmetry) {
    if (history.empty()) {
        throw std::invalid_argument("root_observation requires at least the current board");
    }
    const auto mapping = size.action_permutation(symmetry);
    const int n = size.side();
    auto observation = torch::zeros({kObservationChannels, n, n},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    auto planes = observation.accessor<float, 3>();
    const int frame_count = static_cast<int>(std::min(history.size(), std::size_t{kObservationFrames}));

    for (int age = 0; age < frame_count; ++age) {
        const Board& board = history[history.size() - 1 - age];
        if (board.size() != static_cast<std::size_t>(size.points())) {
            throw std::invalid_argument("board history does not match board_size");
        }
        for (ActionId point = 0; point < size.points(); ++point) {
            if (const auto stone = board[point]) {
                const int channel = 2 * age + (*stone == current ? 0 : 1);
                const auto destination = mapping[point];
                planes[channel][destination / n][destination % n] = 1.0f;
            }
        }
    }
    const int turn_channel = 2 * kObservationFrames + (current == Player::Black ? 0 : 1);
    observation[turn_channel].fill_(1.0f);
    return observation;
}

}  // namespace xiaqi
