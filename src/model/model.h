#pragma once

#include <torch/nn/module.h>

namespace xiaqi {

struct ModelConfig {
    int width = 512;
    int heads = 8;
    int ffn_width = 1408;
    int encoder_layers = 8;
    int decoder_layers = 8;
    double board_rope_base = 100;
    double depth_rope_base = 100;
    double layer_scale = 0.1;

    /// 各宽度与层数为正，width 可均分为 heads 个头，每头维度为 4 的倍数。
    /// RoPE 基数须有限且为正，LayerScale 初值须有限。非法时抛 invalid_argument。
    void validate() const;
    bool operator==(const ModelConfig&) const = default;
};

struct ModelOutput {
    torch::Tensor hidden;  ///< FP32 [B,L,D]，L=K+1。
    torch::Tensor logits;  ///< FP32 [B,L,82]，动作 ID 顺序的原始策略分数。
    torch::Tensor v;       ///< FP32 [B,L]，各深度轮到一方的胜负预测，范围 [-1,1]。
    torch::Tensor d;       ///< FP32 [B,L]，同一视角的终局净分差除以 10。
};

class RootEncoder;
class CausalDecoder;
class PredictionHead;

/// 一个在线 FP32 模型。训练、迁移设备和推理由调用方串行组织。
class MuZeroModel : public torch::nn::Module {
public:
    explicit MuZeroModel(ModelConfig config = {});
    const ModelConfig& config() const { return config_; }
    torch::Device device() const;

    /// 根执子方视角 FP32 [B,18,9,9] -> 同设备 [B,82,D]。0 是 CLS，1+a 是落点 a。
    /// B>0，输入与模型同设备。形状、类型或设备错误抛 invalid_argument。
    torch::Tensor encode(const torch::Tensor& observation);

    /// 同一根、同一版权重的 memory，int64 actions[B,K]、lengths[B] 均与模型同设备。
    /// 0<=length<=K，仅前 length 手为有效 ID 0..81，K=0 时只预测 ROOT。
    /// 返回值持有张量，训练时保留至根记忆的梯度。无效输入抛 invalid_argument。
    ModelOutput decode(const torch::Tensor& memory, const torch::Tensor& actions,
                       const torch::Tensor& action_lengths);

    /// 等价于 decode(encode(observation), actions, action_lengths)，输入只在调用期间借用。
    ModelOutput forward(const torch::Tensor& observation, const torch::Tensor& actions,
                        const torch::Tensor& action_lengths);

private:
    ModelConfig config_;
    std::shared_ptr<RootEncoder> encoder_;
    std::shared_ptr<CausalDecoder> decoder_;
    std::shared_ptr<PredictionHead> policy_, value_, score_;
};

}  // namespace xiaqi
