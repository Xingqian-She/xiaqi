#include "go_observation/root_observation.h"

#include "go_env/go_env.h"

#include <algorithm>

namespace xiaqi {

torch::Tensor root_observation(const GoEnv& env) {
    auto observation = torch::zeros({kObservationChannels, kBoardSize, kBoardSize},
                                    torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    auto planes = observation.accessor<float, 3>();
    const auto history = env.board_history();
    const int frame_count = static_cast<int>(std::min(history.size(), std::size_t{kObservationFrames}));
    const Player current = env.to_play();

    for (int age = 0; age < frame_count; ++age) {
        const Board& board = history[history.size() - 1 - age];
        for (ActionId point = 0; point < kBoardPoints; ++point) {
            if (const auto stone = board[point]) {
                const int channel = 2 * age + (*stone == current ? 0 : 1);
                planes[channel][point / kBoardSize][point % kBoardSize] = 1.0f;
            }
        }
    }
    const int turn_channel = 2 * kObservationFrames + (current == Player::Black ? 0 : 1);
    observation[turn_channel].fill_(1.0f);
    return observation;
}

}  // namespace xiaqi
