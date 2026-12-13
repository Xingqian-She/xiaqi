#pragma once

#include "game_replay/game_replay.h"

#include <torch/types.h>

#include <cstdint>

namespace xiaqi {

struct TrainingWindowOptions {
    BoardSymmetry symmetry = BoardSymmetry::Identity;  ///< 整个窗口的原坐标到训练坐标变换。
    std::int64_t min_policy_visits = 1;  ///< 训练策略所需的最少根边总访问数。固定预算用 1，混合预算用慢搜次数。
};

/// 一个独立的 CPU 窗口，张量均连续。深度 i 的目标对应棋谱局面 t+i。
struct TrainingWindow {
    torch::Tensor root_observation;  ///< float32 [18,9,9]，起点 t 落子前。
    torch::Tensor actions;           ///< int64 [K]，前 action_length 个有效，其余填零。
    std::int64_t action_length;
    torch::Tensor policy_target;     ///< float32 [K+1,82]，有效行按原始次数归一化。
    torch::Tensor value_target;      ///< float32 [K+1]，各局面执子方视角。
    torch::Tensor policy_mask;       ///< bool [K+1]，落子前访问总数达到门槛为真。
    torch::Tensor value_mask;        ///< bool [K+1]，含终局在内的真实局面为真。
    torch::Tensor score_target;      ///< float64 [K+1]，各局面执子方视角的终局净分差，单位为目。
    torch::Tensor score_offset;  ///< float64 [K+1]，有计分时黑为负贴目、白为正贴目，其余为零。
    torch::Tensor score_mask;        ///< bool [K+1]，有终局计分的真实局面为真，含零分差。
};

/// 从 T 手完整棋中取 0 <= t < T 的根，展开 K >= 0 步。起点越界抛出
/// std::out_of_range，负深度或非正访问门槛抛 std::invalid_argument，未知变换抛 std::out_of_range。
/// 根观测、前 min(K,T-t) 手动作和各深度策略使用同一变换。终局监督胜负和可用分差，
/// 认输局整盘屏蔽分差。各项被屏蔽的目标及填充动作均填零。返回值与棋局寿命独立。
TrainingWindow make_training_window(const ReplayedGame& game, int t, int K, TrainingWindowOptions options = {});

}  // namespace xiaqi
