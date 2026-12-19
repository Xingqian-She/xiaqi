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

/// 完整前缀的 [B,1,L,d/2] 相位，顺序为列、行、深度。d 和基数满足 ModelConfig 契约。
/// ROOT、pass 和填充的空间索引均为 0，深度轴按该位置在前缀中的序号旋转。N 同 board_angles。
RotaryAngles prefix_angles_3d(int64_t board_size, const torch::Tensor& memory_indices,
                             int head_dim, double board_base, double depth_base);

/// 沿末维旋转相邻通道，x 与相位在同设备，前导维遵循广播规则。
torch::Tensor rotate_pairs(const torch::Tensor& x, const RotaryAngles& angles);

}  // namespace xiaqi
