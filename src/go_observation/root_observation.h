#pragma once

#include <torch/types.h>

namespace xiaqi {

class GoEnv;

inline constexpr int kObservationFrames = 8;
inline constexpr int kObservationChannels = 2 * kObservationFrames + 2;

/// 读取单盘环境（含终局），返回新分配、连续的 CPU float32 张量 [18, 9, 9]。
/// [2*i, row, col] 和 [2*i+1, row, col] 是 i 手前的己方和对方棋子，
/// 所有帧均相对当前执子方，i=0 为当前帧。缺帧补零，pass 也占一帧。
/// 通道 16、17 分别是整面的黑执子、白执子标志。row=0 对应 GTP 第 1 行。
/// 读取期间须由调用方保证环境没有并发写入。返回的张量与环境独立，可在环境销毁后使用。
torch::Tensor root_observation(const GoEnv& env);

}  // namespace xiaqi
