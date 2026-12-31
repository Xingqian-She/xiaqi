#include "model/attention.h"

#include <ATen/ops/scaled_dot_product_attention.h>

namespace xiaqi {
namespace {

torch::Tensor rms(const torch::Tensor& x) {
    return x * (x.square().mean(-1, true) + 1e-6).rsqrt();
}

torch::Tensor split_heads(const torch::Tensor& x, int heads) {
    return x.unflatten(-1, {heads, -1}).transpose(1, 2);
}

}  // namespace

torch::Tensor normalized_rotary_heads(const torch::Tensor& projected, int heads, const RotaryAngles& angles) {
    return rotate_pairs(rms(split_heads(projected, heads)), angles);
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
                                 const RotaryAngles& query_angles, const RotaryAngles& key_angles,
                                 const std::optional<torch::Tensor>& visible) {
    return attend(query, query_angles, project_kv(source, key_angles), visible);
}

AttentionKV Attention::project_kv(const torch::Tensor& source, const RotaryAngles& angles) {
    return {normalized_rotary_heads(k_->forward(source), heads_, angles), split_heads(v_->forward(source), heads_)};
}

torch::Tensor Attention::attend(const torch::Tensor& query, const RotaryAngles& angles, const AttentionKV& kv,
                                const std::optional<torch::Tensor>& visible) {
    auto q = normalized_rotary_heads(q_->forward(query), heads_, angles);
    auto values = at::scaled_dot_product_attention(q, kv.k, kv.v, visible, 0., false);
    return out_->forward(values.transpose(1, 2).flatten(2));
}

TransformerLayer::TransformerLayer(const ModelConfig& c, bool with_cross)
    : self_(register_module("self", std::make_shared<Attention>(c.width, c.heads))),
      gate_(register_module("gate", linear_without_bias(c.width, c.ffn_width))),
      up_(register_module("up", linear_without_bias(c.width, c.ffn_width))),
      down_(register_module("down", linear_without_bias(c.ffn_width, c.width))) {
    auto gain = [&](const char* name, double value) {
        return register_parameter(name, torch::full({c.width}, value, torch::kFloat32));
    };
    self_norm_ = gain("self_norm", 1);
    self_scale_ = gain("self_scale", c.layer_scale);
    if (with_cross) {
        cross_ = register_module("cross", std::make_shared<Attention>(c.width, c.heads));
        cross_norm_ = gain("cross_norm", 1);
        cross_scale_ = gain("cross_scale", c.layer_scale);
    }
    ffn_norm_ = gain("ffn_norm", 1);
    ffn_scale_ = gain("ffn_scale", c.layer_scale);
}

torch::Tensor TransformerLayer::self_attention(const torch::Tensor& x, const RotaryAngles& angles,
                                               const std::optional<torch::Tensor>& visible) {
    auto normalized = rms(x) * self_norm_;
    return x + self_scale_ * self_->forward(normalized, normalized, angles, angles, visible);
}

AttentionKV TransformerLayer::project_context(const torch::Tensor& source, const RotaryAngles& angles) {
    return cross_->project_kv(source, angles);
}

torch::Tensor TransformerLayer::cross_attention(const torch::Tensor& x, const RotaryAngles& angles,
                                                const AttentionKV& context,
                                                const std::optional<torch::Tensor>& visible) {
    return x + cross_scale_ * cross_->attend(rms(x) * cross_norm_, angles, context, visible);
}

torch::Tensor TransformerLayer::append_group(const torch::Tensor& x, const RotaryAngles& angles,
                                             torch::Tensor window, const torch::Tensor& rows,
                                             const torch::Tensor& depths, const torch::Tensor& visible) {
    auto normalized = rms(x) * self_norm_;
    auto kv = self_->project_kv(normalized, angles);
    window.index_put_({rows,depths}, torch::stack({kv.k,kv.v},1));
    auto history = [&](int part) {
        return window.select(2,part).transpose(1,2).flatten(2,3);
    };
    return x + self_scale_ * self_->attend(normalized,angles,{history(0),history(1)},visible);
}

torch::Tensor TransformerLayer::feed_forward(const torch::Tensor& x) {
    auto normalized = rms(x) * ffn_norm_;
    return x + ffn_scale_ * down_->forward(torch::silu(gate_->forward(normalized)) * up_->forward(normalized));
}

}  // namespace xiaqi
