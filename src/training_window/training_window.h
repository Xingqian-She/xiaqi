#pragma once

#include "game_replay/game_replay.h"

#include <torch/types.h>

#include <cstdint>

namespace xiaqi {

/// 一个独立的 CPU 窗口，张量均连续。深度 i 的目标对应棋谱局面 t+i。
struct TrainingWindow {
    torch::Tensor root_observation;  ///< float32 [18,9,9]，起点 t 落子前。
    torch::Tensor actions;           ///< int64 [K]，前 action_length 个有效，其余填零。
    std::int64_t action_length;
    torch::Tensor policy_target;     ///< float32 [K+1,82]，有效行按原始次数归一化。
    torch::Tensor value_target;      ///< float32 [K+1]，各局面执子方视角。
    torch::Tensor policy_mask;       ///< bool [K+1]，有策略标签的落子前局面为真。
    torch::Tensor value_mask;        ///< bool [K+1]，含终局在内的真实局面为真。
};

/// 从 T 手完整棋中取 0 <= t < T 的根，展开 K >= 0 步。起点越界抛出
/// std::out_of_range，负深度抛出 std::invalid_argument。实际展开 min(K,T-t) 手。
/// 终局只监督价值，填充位的目标和掩码均为零。返回值与棋局寿命独立。
TrainingWindow make_training_window(const ReplayedGame& game, int t, int K);

}  // namespace xiaqi
