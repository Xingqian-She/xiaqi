#pragma once

#include "model/attention.h"
#include <torch/nn/modules/conv.h>
#include <torch/nn/modules/embedding.h>

namespace xiaqi {

class Stem : public torch::nn::Module {
public:
    explicit Stem(int width);
    /// 根观测 [B,18,9,9] -> [B,D,9,9]，各交叉点独立沿 D 做 LayerNorm。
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

class ActionInput : public torch::nn::Module {
public:
    explicit ActionInput(int width);
    /// 同 decode 的输入契约。返回 [B,K+1,D]，填充向量为零，只有有效落点读取对应根位置。
    torch::Tensor forward(const torch::Tensor& memory, const torch::Tensor& actions,
                          const torch::Tensor& lengths);
private:
    torch::Tensor root_;
    torch::nn::Embedding embedding_;
    torch::nn::Linear projection_;
};

class CausalDecoder : public torch::nn::Module {
public:
    explicit CausalDecoder(const ModelConfig& config);
    torch::Tensor forward(const torch::Tensor& memory, const torch::Tensor& actions, const torch::Tensor& lengths);
private:
    ModelConfig config_;
    std::shared_ptr<ActionInput> input_;
    std::vector<std::shared_ptr<TransformerLayer>> layers_;
};

class PredictionHead : public torch::nn::Module {
public:
    PredictionHead(int width, int output);
    torch::Tensor forward(const torch::Tensor& hidden);
private:
    torch::nn::Linear first_, second_;
};

}  // namespace xiaqi
