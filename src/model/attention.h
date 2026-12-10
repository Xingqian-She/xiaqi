#pragma once

#include "model/model.h"
#include <torch/nn/modules/linear.h>
#include <optional>

namespace xiaqi {

torch::nn::Linear linear_without_bias(int input, int output);

/// [B,L,D] 投影拆头、沿头宽做无仿射 RMSNorm，再按位置旋转，返回 [B,H,L,d]。
torch::Tensor normalized_rotary_heads(const torch::Tensor& projected, int heads, const RotaryAngles& angles);

struct AttentionKV { torch::Tensor k, v; };  ///< [B,H,T,d]，K 含归一化与旋转，V 为原投影。

class Attention : public torch::nn::Module {
public:
    Attention(int width, int heads);
    /// query/source 为同设备 [B,L,D]/[B,M,D]。Q/K 各取自身位置表，V 只投影。
    torch::Tensor forward(const torch::Tensor& query, const torch::Tensor& source,
                          const RotaryAngles& query_angles, const RotaryAngles& key_angles, bool causal);
    /// source[B,T,D] -> 可重复读取的 K/V[B,H,T,d]。angles 按键位置广播。
    AttentionKV project_kv(const torch::Tensor& source, const RotaryAngles& angles);
    /// query[B,L,D] 读取同根的 kv。增量前向传 causal=false 和可广播的布尔键掩码，true 可见。
    torch::Tensor attend(const torch::Tensor& query, const RotaryAngles& angles, const AttentionKV& kv,
                         bool causal, const std::optional<torch::Tensor>& visible = {});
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
    /// 本 Decoder 层对根记忆的交叉投影，返回 [B,2,H,N²+1,d]。
    torch::Tensor root_kv(const torch::Tensor& memory, const RotaryAngles& board);
    /// 单 token 推理；window[B,T,2,H,d] 的 (row,depth) 格在注意力之前填入本层新增 K/V。
    torch::Tensor incremental(torch::Tensor x, const RotaryAngles& self_angles, const RotaryAngles& spatial,
                              const torch::Tensor& cross, torch::Tensor window, const torch::Tensor& rows,
                              const torch::Tensor& depths, const torch::Tensor& visible);
private:
    torch::Tensor feed_forward(torch::Tensor x);
    std::shared_ptr<Attention> self_, cross_;
    torch::nn::Linear gate_, up_, down_;
    torch::Tensor self_norm_, self_scale_, cross_norm_, cross_scale_, ffn_norm_, ffn_scale_;
};

}  // namespace xiaqi
