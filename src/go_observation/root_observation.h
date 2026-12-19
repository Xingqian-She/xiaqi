#pragma once

#include "go_env/go_env.h"

#include <torch/types.h>

namespace xiaqi {

inline constexpr int kObservationFrames = 8;
inline constexpr int kObservationChannels = 2 * kObservationFrames + 2;

/// 同步检查单个 CPU float32 根观测 [18,N,N] 并返回支持的棋盘尺寸。
/// 不读取盘面内容，不保留张量。形状、类型、设备或尺寸非法抛 std::invalid_argument。
BoardSize observation_board_size(const torch::Tensor& observation);

/// 读取一盘 N 路环境（含终局），返回新分配、连续的 CPU float32 张量 [18,N,N]。
/// [2*i, row, col] 和 [2*i+1, row, col] 是 i 手前的己方和对方棋子，
/// 所有帧均相对当前执子方，i=0 为当前帧。缺帧补零，pass 也占一帧。
/// 通道 16、17 分别是整面的黑执子、白执子标志。row=0 对应 GTP 第 1 行。
/// 读取期间须由调用方保证环境没有并发写入。返回的张量与环境独立，可在环境销毁后使用。
torch::Tensor root_observation(const GoEnv& env);

/// history 按时间顺序排列，末帧是目标局面，current 是该局面的执子方。
/// 同步借用非空历史，最多读取末尾八帧。空视图或所读帧长度不等于 N² 抛 std::invalid_argument。
/// 所有历史帧按同一 symmetry 映射交叉点，默认原坐标。未知变换抛 std::out_of_range。
/// 张量的通道、形状和所有权与环境入口相同。
torch::Tensor root_observation(BoardSize size, std::span<const Board> history, Player current,
                               BoardSymmetry symmetry = BoardSymmetry::Identity);

}  // namespace xiaqi
