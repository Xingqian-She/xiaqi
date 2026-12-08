#pragma once

#include "model/model.h"
#include <torch/nn/modules/linear.h>

namespace xiaqi {

/// 模块内共用的位置表，两个 FP32 张量形状均为 [位置,head_dim/2]。
struct RotaryAngles { torch::Tensor cosine, sine; };
RotaryAngles board_angles(int head_dim, double base, torch::Device device);
RotaryAngles depth_angles(int length, int head_dim, double base, torch::Device device);
torch::Tensor rotate_pairs(const torch::Tensor& x, const RotaryAngles& angles);

torch::nn::Linear linear_without_bias(int input, int output);

class Attention : public torch::nn::Module {
public:
    Attention(int width, int heads);
    /// query/source 为同设备 [B,N,D]/[B,M,D]。RoPE 仅用于同长的自注意力。
    torch::Tensor forward(const torch::Tensor& query, const torch::Tensor& source,
                          const RotaryAngles* angles, bool causal);
private:
    int heads_;
    torch::nn::Linear q_, k_, v_, out_;
};

/// 每条残差分支各有 pre-RMSNorm 增益和 LayerScale。
class TransformerLayer : public torch::nn::Module {
public:
    TransformerLayer(const ModelConfig& config, bool decoder);
    torch::Tensor forward(torch::Tensor x, const RotaryAngles& angles, const torch::Tensor& memory = {});
private:
    std::shared_ptr<Attention> self_, cross_;
    torch::nn::Linear gate_, up_, down_;
    torch::Tensor self_norm_, self_scale_, cross_norm_, cross_scale_, ffn_norm_, ffn_scale_;
};

}  // namespace xiaqi
