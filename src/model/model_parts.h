#pragma once

#include "model/attention.h"
#include <torch/nn/modules/conv.h>

namespace xiaqi {

class Stem : public torch::nn::Module {
public:
    explicit Stem(int width);
    /// 根观测 [B,18,N,N] -> [B,D,N,N]，各交叉点独立沿 D 做 LayerNorm。
    torch::Tensor forward(const torch::Tensor& x);
private:
    torch::nn::Conv2d input_;
    std::vector<torch::nn::Conv2d> residual_;
    std::vector<torch::Tensor> gains_;
};

class RootEncoder : public torch::nn::Module {
public:
    explicit RootEncoder(const ModelConfig& config);
    torch::Tensor forward(const torch::Tensor& observation);
    torch::Device device() const { return cls_.device(); }
private:
    ModelConfig config_;
    std::shared_ptr<Stem> stem_;
    torch::Tensor cls_;
    std::vector<std::shared_ptr<TransformerLayer>> layers_;
};

/// 有效动作 ID -> 根记忆索引。points=N²，落点取 1+a，pass 取 0。
torch::Tensor action_memory_indices(const torch::Tensor& actions, int64_t points);

struct ActionSequence {
    torch::Tensor inputs;          ///< [B,K+1,D]，填充向量为零。
    torch::Tensor memory_indices;  ///< [B,K+1]，ROOT、pass 与右填充取空间特殊索引 0。
};

class ActionInput : public torch::nn::Module {
public:
    explicit ActionInput(int width);
    /// memory 已通过 prepare_root 校验。仅投影各行有效动作对应的根位置。
    ActionSequence forward(const torch::Tensor& memory, const torch::Tensor& actions, const torch::Tensor& lengths);
    /// 返回 [B,1,D]。ROOT 广播学习向量，动作行按各自的根记忆索引读取并投影。
    torch::Tensor token(const torch::Tensor& memory, const torch::Tensor& rows, const torch::Tensor& slots, bool root);
private:
    torch::Tensor root_;
    torch::nn::Linear projection_;
};

struct DecodedPrefix {
    torch::Tensor hidden;
    RotaryAngles query_angles;  ///< 和交叉注意力共用的二维 query 相位。
};

class CausalDecoder : public torch::nn::Module {
public:
    explicit CausalDecoder(const ModelConfig& config);
    DecodedPrefix forward(const torch::Tensor& memory, int64_t board_size, const RotaryAngles& board,
                          const torch::Tensor& actions, const torch::Tensor& lengths);
    /// 返回各层交叉 K/V[B,层,2,H,N²+1,d]，仅在当前根及权重下有效。
    torch::Tensor root_kv(const torch::Tensor& memory, const RotaryAngles& board);
    /// 单 token 前向。对 window[B,T,层,2,H,d] 原位写入各行当前深度，返回 [B,1,D]。
    torch::Tensor incremental(const torch::Tensor& memory, const torch::Tensor& slots, bool root,
                              const RotaryAngles& self_angles, const RotaryAngles& spatial, const torch::Tensor& cross,
                              torch::Tensor window, const torch::Tensor& rows, const torch::Tensor& depths,
                              const torch::Tensor& visible);
private:
    ModelConfig config_;
    std::shared_ptr<ActionInput> input_;
    std::vector<std::shared_ptr<TransformerLayer>> layers_;
};

class SpatialPolicyHead : public torch::nn::Module {
public:
    explicit SpatialPolicyHead(const ModelConfig& config);
    /// 根记忆 -> [B,N²+1,D]，各头 K 已归一化、旋转并乘增益，按动作 ID 排列。
    torch::Tensor prepare_keys(const torch::Tensor& memory, const RotaryAngles& board);
    /// 整段 hidden 和二维 Q 相位 -> 原始 logits。keys 与 prepare_keys 的根和权重一致。
    torch::Tensor forward(const DecodedPrefix& prefix, const torch::Tensor& keys);
private:
    int heads_;
    torch::nn::Linear q_, k_;
    torch::Tensor gain_raw_;
};

class PredictionHead : public torch::nn::Module {
public:
    /// initial_scale 仅缩放末层初始权重。forward 将最后一维 width 映射到 output。
    PredictionHead(int width, int output, double initial_scale = 1.);
    torch::Tensor forward(const torch::Tensor& hidden);
private:
    torch::nn::Linear first_, second_;
};

class ScoreBelief : public torch::nn::Module {
public:
    explicit ScoreBelief(int width);
    /// 已校验的 hidden[B,L,D] 和棋盘边长 -> 所有面积差的原始 logits。
    torch::Tensor forward(const torch::Tensor& hidden, int64_t side);
private:
    torch::nn::Linear state_, coordinate_, readout_;
};

}  // namespace xiaqi
