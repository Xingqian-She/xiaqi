#pragma once

#include <torch/types.h>

namespace xiaqi {

/// 两张同设备 FP32 表，末维按相邻通道对排列，可广播到 [B,H,L,d/2]。
struct RotaryAngles { torch::Tensor cosine, sine; };

/// 方盘中心是否为交叉点。模型只要求边长为正奇数，实际对局允许的尺寸由 BoardSize 限定。
constexpr bool has_tengen(int64_t board_size) {
    return board_size > 0 && board_size % 2 == 1;
}

/// N 为正奇数，每轴至少一个平面，base 有限且为正。返回 [1+N²,2*pairs_per_axis]，
/// 天元为原点，先列后行，首行 CLS 精确取 (-1,0)。无天元时抛 std::invalid_argument。
RotaryAngles board_angles(int64_t board_size, int pairs_per_axis, double base, torch::Device device);

/// 用同设备的 int64 根记忆索引 [B,L]（0..N²）选相位，返回 [B,1,L,2*pairs_per_axis]。
RotaryAngles select_angles(const RotaryAngles& board, const torch::Tensor& memory_indices);

/// 三维相位表 [T,1+N²,d/2]，先列后行再深度。T 是含 ROOT 的组数，独立于组内向量数。
/// 第 0 列供 CLS、ROOT 和 pass 共用，空间相位固定为 π。d 和基数满足 ModelConfig 契约。
RotaryAngles board_depth_angles(int64_t board_size, int64_t groups, int head_dim,
                               double board_base, double depth_base, torch::Device device);

/// 沿末维旋转相邻通道，x 与相位在同设备，前导维遵循广播规则。
torch::Tensor rotate_pairs(const torch::Tensor& x, const RotaryAngles& angles);

}  // namespace xiaqi
