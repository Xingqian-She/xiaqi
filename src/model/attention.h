#pragma once

#include "model/model.h"
#include <torch/nn/modules/linear.h>
#include <optional>

namespace xiaqi {

torch::nn::Linear linear_without_bias(int input, int output);

/// [B,L,D] 投影拆头、沿头宽做无仿射 RMSNorm，再按位置旋转，返回 [B,H,L,d]。
torch::Tensor normalized_rotary_heads(const torch::Tensor& projected, int heads, const RotaryAngles& angles);

class Attention : public torch::nn::Module {
public:
    Attention(int width, int heads);
    /// query/source 为同设备 [B,L,D]/[B,M,D]。Q/K 各取自身位置表，V 只投影。
    torch::Tensor forward(const torch::Tensor& query, const torch::Tensor& source,
                          const RotaryAngles& query_angles, const RotaryAngles& key_angles, bool causal);
private:
    int heads_;
    torch::nn::Linear q_, k_, v_, out_;
};

struct RootAttention {
    const torch::Tensor& memory;
    const RotaryAngles& query_angles;
    const RotaryAngles& key_angles;
};

/// 每条残差分支各有 pre-RMSNorm 增益和 LayerScale。
class TransformerLayer : public torch::nn::Module {
public:
    TransformerLayer(const ModelConfig& config, bool decoder);
    torch::Tensor forward(torch::Tensor x, const RotaryAngles& self_angles,
                          const std::optional<RootAttention>& root = std::nullopt);
private:
    std::shared_ptr<Attention> self_, cross_;
    torch::nn::Linear gate_, up_, down_;
    torch::Tensor self_norm_, self_scale_, cross_norm_, cross_scale_, ffn_norm_, ffn_scale_;
};

}  // namespace xiaqi
