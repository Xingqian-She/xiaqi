#include "model/model_parts.h"

namespace xiaqi {

ScoreBelief::ScoreBelief(int width)
    : state_(register_module("state", linear_without_bias(width,64))),
      coordinate_(register_module("coordinate", linear_without_bias(3,64))),
      readout_(register_module("readout", linear_without_bias(64,1))) {}

torch::Tensor ScoreBelief::forward(const torch::Tensor& hidden, int64_t side) {
    const int64_t area = side*side;
    auto k = torch::arange(-area,area+1,hidden.options());
    auto features = torch::stack({k/(2.*side),1-2*k.remainder(2),k.abs().eq(area).to(k.dtype())},1);
    auto x = state_->forward(hidden).unsqueeze(-2) + coordinate_->forward(features);
    return readout_->forward(torch::silu(x)).squeeze(-1);
}

torch::Tensor MuZeroModel::score_logits(const torch::Tensor& hidden, int64_t side) {
    if (side <= 0 || side%2 == 0 || side > 2147483647 || !hidden.defined() ||
        hidden.dim() != 3 || hidden.size(0) < 1 || hidden.size(1) < 1 ||
        hidden.size(2) != config_.width || hidden.device() != device() || hidden.scalar_type() != torch::kFloat32)
        throw std::invalid_argument("expected positive odd board size and FP32 hidden [B,L,D] on model device");
    return belief_->forward(hidden,side);
}

}  // namespace xiaqi
