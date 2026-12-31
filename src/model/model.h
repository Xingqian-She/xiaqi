#pragma once

#include "model/rotary.h"
#include <torch/nn/module.h>

namespace xiaqi {

struct ModelConfig {
    int width = 512;
    int heads = 8;
    int ffn_width = 1408;
    int representation_layers = 12;
    int dynamics_layers = 6;
    int prediction_layers = 2;
    int latent_tokens = 4;
    int value_hidden_dim = 256;
    double board_rope_base = 24;
    double depth_rope_base = 14;
    double layer_scale = 0.1;

    /// 各宽度、层数和组长为正，width 可均分为 heads 个头，每头至少 8 维且为 4 的倍数。
    /// RoPE 基数须有限且为正，LayerScale 初值须有限。非法时抛 invalid_argument。
    void validate() const;
    bool operator==(const ModelConfig&) const = default;
};

/// FP32。整窗 T=K+1 含 ROOT，叶推理 T=1。训练只使用各行有效位置。
struct ModelOutput {
    torch::Tensor logits;  ///< [B,T,N²+1]，行优先落点和末位 pass，未做合法掩码或 softmax。
    torch::Tensor v;       ///< [B,T]，每个位置轮到一方的胜负价值，范围 [-1,1]。
};

class RootEncoder;
class Dynamics;
class Prediction;
class PolicyHead;
class ValueHead;

/// 表征、动力学、预测及双头。调用方串行组织训练、推理及设备迁移，所有张量在模型设备上。
/// 训练保留至根记忆的计算图。推理时由调用方使用 InferenceMode，更新或加载后重新编码。
class PolicyValueModel : public torch::nn::Module {
public:
    explicit PolicyValueModel(ModelConfig config = {});
    const ModelConfig& config() const { return config_; }
    torch::Device device() const;

    /// 根执子方视角 FP32 [B,18,N,N] -> H₀[B,1+N²,D]。0 是 CLS，1+a 是落点 a。
    /// B>0，N 是正奇数，形状、类型或设备错误抛 invalid_argument。
    torch::Tensor encode(const torch::Tensor& observation);

    /// 使用同一权重的 H₀、int64 actions[B,K] 与有效手数 action_lengths[B] 预测整窗。
    /// 0<=length<=K，有效 ID 为 0..N²，N² 为 pass。右填充任意，K=0 仅预测 ROOT。
    /// 无效输入抛 invalid_argument。返回张量持有结果，输入只在调用期间借用。
    ModelOutput decode(const torch::Tensor& memory, const torch::Tensor& actions,
                       const torch::Tensor& action_lengths);

    /// 与 decode 同一输入契约。完整重算本段动力学，每行只读末个有效位置，T=1。
    ModelOutput predict_leaf(const torch::Tensor& memory, const torch::Tensor& actions,
                             const torch::Tensor& action_lengths);

    /// 等价于 decode(encode(observation), actions, action_lengths)。
    ModelOutput forward(const torch::Tensor& observation, const torch::Tensor& actions,
                        const torch::Tensor& action_lengths);

private:
    friend class SearchInference;
    enum class ReadPositions { Window, Leaf };
    ModelOutput full_prefix(const torch::Tensor& memory, const torch::Tensor& actions,
                            const torch::Tensor& lengths, ReadPositions positions);
    int64_t check_memory(const torch::Tensor& memory) const;
    ModelOutput readout(const torch::Tensor& memory, const torch::Tensor& z,
                        const RotaryAngles& board, const RotaryAngles& queries,
                        const RotaryAngles& latent, const torch::Tensor& visible);
    ModelConfig config_;
    std::shared_ptr<RootEncoder> representation_;
    std::shared_ptr<Dynamics> dynamics_;
    std::shared_ptr<Prediction> prediction_;
    std::shared_ptr<PolicyHead> policy_;
    std::shared_ptr<ValueHead> value_;
};

}  // namespace xiaqi
