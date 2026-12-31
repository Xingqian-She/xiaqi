#pragma once

#include "model/attention.h"
#include "model/prefix.h"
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

/// 一个局面对应 M 个不同的可学习身份，所有手与棋盘尺寸共享。
class ActionInput : public torch::nn::Module {
public:
    ActionInput(int width, int tokens);
    /// 对齐有效动作与 ROOT，返回 [B,T,M,D]。只有有效位置参与后续读出。
    torch::Tensor forward(const torch::Tensor& memory, const Prefix& prefix);
    /// 给每行生成 ROOT 或末个动作的输入 [B,M,D]。slots 是当前组的记忆下标 [B]。
    torch::Tensor group(const torch::Tensor& memory, const torch::Tensor& rows, const torch::Tensor& slots, bool root);
private:
    torch::Tensor root_, identities_;
    torch::nn::Linear projection_;
};

/// 先读同段的组历史，再读 H₀。positions、prefix、memory 以及可选的 cross 必须来自同一行序。
class Dynamics : public torch::nn::Module {
public:
    explicit Dynamics(const ModelConfig& config);
    /// H₀[B,A,D] -> 各层读根 K/V [B,G,2,H,A,d]，与当前各层权重绑定。
    torch::Tensor root_kv(const torch::Tensor& memory, const RotaryAngles& board);
    /// 整段计算 Z[B,T,M,D]。训练时保留计算图，latent 是每组按自身坐标旋转的三维相位。
    torch::Tensor forward(const torch::Tensor& memory, const Prefix& prefix, const PositionTable& positions,
                          const RotaryAngles& latent, const torch::Tensor& cross = {});
    /// 当前一组 Z[B,M,D]。临时 window[B,T,G,2,H,M,d] 已按各自段内路径收集，
    /// 原位填各行新组。只用于无梯度推理；每批同为起段或同为动作。
    torch::Tensor append(const torch::Tensor& memory, const Prefix& prefix, const PositionTable& positions,
                         const RotaryAngles& latent, const torch::Tensor& cross, torch::Tensor window,
                         const torch::Tensor& rows, const torch::Tensor& visible);
private:
    std::shared_ptr<ActionInput> input_;
    std::vector<std::shared_ptr<TransformerLayer>> layers_;
};

/// 每层先读取可见的潜向量，再独立更新每张棋盘。输出只供双头读取，不写回 Z。
class Prediction : public torch::nn::Module {
public:
    explicit Prediction(const ModelConfig& config);
    /// 从同一份 H₀[B,A,D] 读取 Z[B,T,M,D]。queries 按手分组，[1,1,T*A,d/2] 是整窗，
    /// [B,1,A,d/2] 只读末位。visible 与查询行对齐，返回 [B,读出手数,A,D]。
    torch::Tensor forward(const torch::Tensor& memory, const torch::Tensor& z, const RotaryAngles& board,
                          const RotaryAngles& queries, const RotaryAngles& latent, const torch::Tensor& visible);
private:
    std::vector<std::shared_ptr<TransformerLayer>> layers_;
};

class PolicyHead : public torch::nn::Module {
public:
    explicit PolicyHead(int width);
    /// [B,T,A,D] -> [B,T,A]，落点共享打分，CLS 单独给出末位 pass。
    torch::Tensor forward(const torch::Tensor& boards);
private:
    torch::nn::Linear point_, pass_;
};

class ValueHead : public torch::nn::Module {
public:
    ValueHead(int width, int hidden);
    /// 同一批棋盘的 CLS[B,T,D] -> 执子方胜负价值 [B,T]。
    torch::Tensor forward(const torch::Tensor& cls);
private:
    torch::nn::Linear first_, second_;
};

}  // namespace xiaqi
