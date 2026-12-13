#pragma once

#include "model/rotary.h"
#include <torch/nn/module.h>

namespace xiaqi {

struct ModelConfig {
    int width = 768;
    int heads = 12;
    int ffn_width = 2112;
    int encoder_layers = 32;
    int decoder_layers = 4;
    double board_rope_base = 24;
    double depth_rope_base = 14;
    double layer_scale = 0.1;

    /// 各宽度与层数为正，width 可均分为 heads 个头，每头维度至少 8 且为 4 的倍数。
    /// RoPE 基数须有限且为正，LayerScale 初值须有限。非法时抛 invalid_argument。
    void validate() const;
    bool operator==(const ModelConfig&) const = default;
};

struct ModelOutput {
    torch::Tensor hidden;  ///< FP32 [B,L,D]，L=K+1。
    torch::Tensor logits;  ///< FP32 [B,L,N²+1]，行优先落点，末项为 pass 的原始分数。
    torch::Tensor v;       ///< FP32 [B,L]，各深度轮到一方的胜负预测，范围 [-1,1]。
    torch::Tensor score_mean;   ///< FP32 [B,L]，各深度轮到一方的终局净分差均值，目。
    torch::Tensor score_stdev;  ///< FP32 [B,L]，同一分差的非负标准差，目。
};

class RootEncoder;
class CausalDecoder;
class PredictionHead;
class ScoreBelief;
class SpatialPolicyHead;

/// 持有一批同尺寸的根记忆、二维相位及已融合策略增益的 K。复制只读上下文共享张量。
/// 调用方保持根记忆、模型权重及设备稳定，换根、更新或加载权重后须重新准备。
class PreparedRoot {
public:
    int64_t board_size() const { return board_size_; }
private:
    friend class MuZeroModel;
    friend class SearchInference;
    PreparedRoot() = default;
    int64_t board_size_;
    torch::Tensor memory_, policy_keys_;
    RotaryAngles board_angles_;
    std::weak_ptr<SpatialPolicyHead> owner_;
};

/// 一个在线 FP32 模型。训练、迁移设备和推理由调用方串行组织。
class MuZeroModel : public torch::nn::Module {
public:
    explicit MuZeroModel(ModelConfig config = {});
    const ModelConfig& config() const { return config_; }
    torch::Device device() const;

    /// 根执子方视角 FP32 [B,18,N,N] -> 同设备 [B,1+N²,D]。0 是 CLS，1+a 是落点 a。
    /// B>0，N 为正奇数，输入与模型同设备。形状、类型或设备错误抛 invalid_argument。
    torch::Tensor encode(const torch::Tensor& observation);

    /// 从本模型的 FP32 根记忆准备可供多个前缀复用的策略 K。形状、类型或设备错误抛
    /// invalid_argument。训练保留计算图，多个前缀的损失可一起反传。搜索在推理模式下准备。
    PreparedRoot prepare_root(const torch::Tensor& memory);

    /// 同一根、同一版权重的 memory，int64 actions[B,K]、lengths[B] 均与模型同设备。
    /// 0<=length<=K，仅前 length 手为有效 ID 0..N²，N² 为 pass，K=0 时只预测 ROOT。
    /// 返回值持有张量，训练时保留至根记忆的梯度。无效输入抛 invalid_argument。
    ModelOutput decode(const torch::Tensor& memory, const torch::Tensor& actions,
                       const torch::Tensor& action_lengths);

    /// 复用本模型 prepare_root 的结果，同上面的动作与返回契约。异模型或异设备抛 invalid_argument。
    ModelOutput decode(const PreparedRoot& root, const torch::Tensor& actions,
                       const torch::Tensor& action_lengths);

    /// 等价于 decode(encode(observation), actions, action_lengths)，输入只在调用期间借用。
    ModelOutput forward(const torch::Tensor& observation, const torch::Tensor& actions,
                        const torch::Tensor& action_lengths);

    /// 仅供训练和离线评估。输入本模型同设备 FP32 hidden[B,L,D] 和正奇数边长 N。
    /// 返回 [B,L,2N²+1] 原始 logits，索引 j 表示当前方面积差 j-N²，净分差还需加
    /// 对应位置的有符号贴目。保留至 hidden 的梯度。形状、类型、设备或边长有误抛 invalid_argument。
    torch::Tensor score_logits(const torch::Tensor& hidden, int64_t board_size);

private:
    friend class SearchInference;
    ModelOutput readout(const torch::Tensor& hidden, const RotaryAngles& spatial, const torch::Tensor& keys);
    ModelConfig config_;
    std::shared_ptr<RootEncoder> encoder_;
    std::shared_ptr<CausalDecoder> decoder_;
    std::shared_ptr<SpatialPolicyHead> policy_;
    std::shared_ptr<PredictionHead> value_, score_;
    std::shared_ptr<ScoreBelief> belief_;
};

}  // namespace xiaqi
