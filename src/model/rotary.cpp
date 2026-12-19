#include "model/rotary.h"
#include <cmath>
#include <stdexcept>

namespace xiaqi {
namespace {

torch::Tensor frequencies(int pairs, double base, torch::Device device) {
    auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    // 单平面取对数频带中点，小模型也能辨认跨盘的有符号位移。
    if (pairs == 1) return torch::full({1}, 1 / std::sqrt(base), options);
    return torch::exp(torch::arange(pairs, options) * (-std::log(base) / pairs));
}

}  // namespace

RotaryAngles board_angles(int64_t board_size, int pairs_per_axis, double base, torch::Device device) {
    if (!has_tengen(board_size)) {
        throw std::invalid_argument("board RoPE requires a positive odd board size");
    }
    auto frequency = frequencies(pairs_per_axis, base, device);
    auto axis = torch::arange(board_size, frequency.options()) - board_size / 2;
    auto columns = axis.repeat({board_size});
    auto rows = axis.repeat_interleave(board_size);
    auto phase = torch::cat({torch::outer(columns, frequency), torch::outer(rows, frequency)}, 1);
    auto cls = torch::ones({1, 2 * pairs_per_axis}, frequency.options());
    return {torch::cat({-cls, phase.cos()}), torch::cat({torch::zeros_like(cls), phase.sin()})};
}

RotaryAngles select_angles(const RotaryAngles& board, const torch::Tensor& memory_indices) {
    return {board.cosine.index({memory_indices}).unsqueeze(1),
            board.sine.index({memory_indices}).unsqueeze(1)};
}

RotaryAngles prefix_angles_3d(int64_t board_size, const torch::Tensor& memory_indices,
                             int head_dim, double board_base, double depth_base) {
    const int pairs = head_dim / 2;
    const int spatial_pairs = 3LL * pairs / 8;
    auto board = board_angles(board_size, spatial_pairs, board_base, memory_indices.device());
    auto spatial = select_angles(board, memory_indices);
    auto frequency = frequencies(pairs - 2 * spatial_pairs, depth_base, memory_indices.device());
    auto depth = torch::outer(torch::arange(memory_indices.size(1), frequency.options()), frequency);
    auto append = [&](const torch::Tensor& xy, const torch::Tensor& t) {
        return torch::cat({xy, t.expand({memory_indices.size(0), 1, -1, -1})}, -1);
    };
    return {append(spatial.cosine, depth.cos()), append(spatial.sine, depth.sin())};
}

torch::Tensor rotate_pairs(const torch::Tensor& x, const RotaryAngles& angles) {
    auto pairs = x.unflatten(-1, {-1, 2});
    auto even = pairs.select(-1, 0), odd = pairs.select(-1, 1);
    return torch::stack({even * angles.cosine - odd * angles.sine,
                         even * angles.sine + odd * angles.cosine}, -1).flatten(-2);
}

}  // namespace xiaqi
