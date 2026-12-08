#include "model/attention.h"
#include "go_env/go_action.h"

#include <ATen/ops/scaled_dot_product_attention.h>
#include <cmath>

namespace xiaqi {
namespace {

torch::Tensor frequencies(int pairs, double base, torch::Device device) {
    auto index = torch::arange(pairs, torch::TensorOptions().device(device).dtype(torch::kFloat32));
    return torch::exp(index * (-std::log(base) / pairs));
}

torch::Tensor rms(const torch::Tensor& x) {
    return x * (x.square().mean(-1, true) + 1e-6).rsqrt();
}

}  // namespace

RotaryAngles board_angles(int head_dim, double base, torch::Device device) {
    auto frequency = frequencies(head_dim / 4, base, device);
    auto axis = torch::arange(kBoardSize, frequency.options()) - kBoardSize / 2;
    auto columns = axis.repeat({kBoardSize});
    auto rows = axis.repeat_interleave(kBoardSize);
    auto angles = torch::cat({torch::outer(columns, frequency), torch::outer(rows, frequency)}, 1);
    auto cls = torch::ones({1, head_dim / 2}, frequency.options());
    return {torch::cat({-cls, angles.cos()}), torch::cat({torch::zeros_like(cls), angles.sin()})};
}

RotaryAngles depth_angles(int length, int head_dim, double base, torch::Device device) {
    auto frequency = frequencies(head_dim / 2, base, device);
    auto angles = torch::outer(torch::arange(length, frequency.options()), frequency);
    return {angles.cos(), angles.sin()};
}

torch::Tensor rotate_pairs(const torch::Tensor& x, const RotaryAngles& angles) {
    auto pairs = x.unflatten(-1, {-1, 2});
    auto even = pairs.select(-1, 0), odd = pairs.select(-1, 1);
    return torch::stack({even * angles.cosine - odd * angles.sine,
                         even * angles.sine + odd * angles.cosine}, -1).flatten(-2);
}

torch::nn::Linear linear_without_bias(int input, int output) {
    return torch::nn::Linear(torch::nn::LinearOptions(input, output).bias(false));
}

Attention::Attention(int width, int heads)
    : heads_(heads), q_(register_module("q", linear_without_bias(width, width))),
      k_(register_module("k", linear_without_bias(width, width))),
      v_(register_module("v", linear_without_bias(width, width))),
      out_(register_module("out", linear_without_bias(width, width))) {}

torch::Tensor Attention::forward(const torch::Tensor& query, const torch::Tensor& source,
                                 const RotaryAngles* angles, bool causal) {
    auto split = [this](torch::Tensor x) { return x.unflatten(-1, {heads_, -1}).transpose(1, 2); };
    auto q = rms(split(q_->forward(query)));
    auto k = rms(split(k_->forward(source)));
    if (angles) {
        q = rotate_pairs(q, *angles);
        k = rotate_pairs(k, *angles);
    }
    auto values = at::scaled_dot_product_attention(q, k, split(v_->forward(source)), {}, 0., causal);
    return out_->forward(values.transpose(1, 2).flatten(2));
}

TransformerLayer::TransformerLayer(const ModelConfig& c, bool decoder)
    : self_(register_module("self", std::make_shared<Attention>(c.width, c.heads))),
      gate_(register_module("gate", linear_without_bias(c.width, c.ffn_width))),
      up_(register_module("up", linear_without_bias(c.width, c.ffn_width))),
      down_(register_module("down", linear_without_bias(c.ffn_width, c.width))) {
    auto gain = [&](const char* name, double value) {
        return register_parameter(name, torch::full({c.width}, value, torch::kFloat32));
    };
    self_norm_ = gain("self_norm", 1);
    self_scale_ = gain("self_scale", c.layer_scale);
    if (decoder) {
        cross_ = register_module("cross", std::make_shared<Attention>(c.width, c.heads));
        cross_norm_ = gain("cross_norm", 1);
        cross_scale_ = gain("cross_scale", c.layer_scale);
    }
    ffn_norm_ = gain("ffn_norm", 1);
    ffn_scale_ = gain("ffn_scale", c.layer_scale);
}

torch::Tensor TransformerLayer::forward(torch::Tensor x, const RotaryAngles& angles, const torch::Tensor& memory) {
    auto normalized = rms(x) * self_norm_;
    x = x + self_scale_ * self_->forward(normalized, normalized, &angles, cross_ != nullptr);
    if (cross_) {
        x = x + cross_scale_ * cross_->forward(rms(x) * cross_norm_, memory, nullptr, false);
    }
    normalized = rms(x) * ffn_norm_;
    return x + ffn_scale_ * down_->forward(torch::silu(gate_->forward(normalized)) * up_->forward(normalized));
}

}  // namespace xiaqi
