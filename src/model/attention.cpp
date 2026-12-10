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
                                 const RotaryAngles& query_angles, const RotaryAngles& key_angles, bool causal) {
    return attend(query, query_angles, project_kv(source, key_angles), causal);
}

AttentionKV Attention::project_kv(const torch::Tensor& source, const RotaryAngles& angles) {
    return {normalized_rotary_heads(k_->forward(source), heads_, angles), split_heads(v_->forward(source), heads_)};
}

torch::Tensor Attention::attend(const torch::Tensor& query, const RotaryAngles& angles, const AttentionKV& kv,
                                bool causal, const std::optional<torch::Tensor>& visible) {
    auto q = normalized_rotary_heads(q_->forward(query), heads_, angles);
    auto values = at::scaled_dot_product_attention(q, kv.k, kv.v, visible, 0., causal);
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

torch::Tensor TransformerLayer::forward(torch::Tensor x, const RotaryAngles& self_angles,
                                        const std::optional<RootAttention>& root) {
    auto normalized = rms(x) * self_norm_;
    x = x + self_scale_ * self_->forward(normalized, normalized, self_angles, self_angles, cross_ != nullptr);
    if (cross_) {
        const auto& source = root.value();
        x = x + cross_scale_ * cross_->forward(rms(x) * cross_norm_, source.memory,
                                               source.query_angles, source.key_angles, false);
    }
    return feed_forward(x);
}

torch::Tensor TransformerLayer::feed_forward(torch::Tensor x) {
    auto normalized = rms(x) * ffn_norm_;
    return x + ffn_scale_ * down_->forward(torch::silu(gate_->forward(normalized)) * up_->forward(normalized));
}

torch::Tensor TransformerLayer::root_kv(const torch::Tensor& memory, const RotaryAngles& board) {
    auto kv = cross_->project_kv(memory, board);
    return torch::stack({kv.k,kv.v},1);
}

torch::Tensor TransformerLayer::incremental(torch::Tensor x, const RotaryAngles& self_angles, const RotaryAngles& spatial,
                                            const torch::Tensor& cross, torch::Tensor window, const torch::Tensor& rows,
                                            const torch::Tensor& depths, const torch::Tensor& visible) {
    auto normalized = rms(x) * self_norm_;
    auto kv = self_->project_kv(normalized,self_angles);
    window.index_put_({rows,depths}, torch::stack({kv.k.squeeze(2),kv.v.squeeze(2)},1));
    AttentionKV history{window.select(2,0).transpose(1,2), window.select(2,1).transpose(1,2)};
    x = x + self_scale_ * self_->attend(normalized,self_angles,history,false,visible);
    x = x + cross_scale_ * cross_->attend(rms(x) * cross_norm_,spatial,{cross.select(1,0),cross.select(1,1)},false);
    return feed_forward(x);
}

}  // namespace xiaqi
