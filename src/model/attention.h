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
                          const RotaryAngles& query_angles, const RotaryAngles& key_angles,
                          const std::optional<torch::Tensor>& visible = {});
    /// source[B,T,D] -> 可重复读取的 K/V[B,H,T,d]。angles 按键位置广播。
    AttentionKV project_kv(const torch::Tensor& source, const RotaryAngles& angles);
    /// query[B,L,D] 读取同根的 kv。两种入口都使用可广播至 [B,H,L,T] 的布尔掩码，true 可见。
    torch::Tensor attend(const torch::Tensor& query, const RotaryAngles& angles, const AttentionKV& kv,
                         const std::optional<torch::Tensor>& visible = {});
private:
    int heads_;
    torch::nn::Linear q_, k_, v_, out_;
};

/// pre-RMSNorm 与 LayerScale 残差子层。三个网络按各自顺序组合，所有输入只在调用期间借用。
class TransformerLayer : public torch::nn::Module {
public:
    TransformerLayer(const ModelConfig& config, bool with_cross);
    /// [B,L,D] 自注意力，visible 省略时同一行内全可见。
    torch::Tensor self_attention(const torch::Tensor& x, const RotaryAngles& angles,
                                 const std::optional<torch::Tensor>& visible = {});
    /// 仅 with_cross 层使用。同一层可以复用给定记忆的投影，更新权重后失效。
    AttentionKV project_context(const torch::Tensor& source, const RotaryAngles& angles);
    torch::Tensor cross_attention(const torch::Tensor& x, const RotaryAngles& angles, const AttentionKV& context,
                                  const std::optional<torch::Tensor>& visible = {});
    /// 增量推理 [B,M,D]。先向临时 window[B,T,2,H,M,d] 各行当前深度写入全部 M 个 K/V，
    /// 再读取同段历史及本组。推理专用，window 不可与持久池别名。
    torch::Tensor append_group(const torch::Tensor& x, const RotaryAngles& angles, torch::Tensor window,
                               const torch::Tensor& rows, const torch::Tensor& depths, const torch::Tensor& visible);
    /// 逐位置 SwiGLU，保留输入形状并加回残差。
    torch::Tensor feed_forward(const torch::Tensor& x);
private:
    std::shared_ptr<Attention> self_, cross_;
    torch::nn::Linear gate_, up_, down_;
    torch::Tensor self_norm_, self_scale_, cross_norm_, cross_scale_, ffn_norm_, ffn_scale_;
};

}  // namespace xiaqi
