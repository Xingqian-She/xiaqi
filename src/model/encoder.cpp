#include "model/model_parts.h"
#include "go_observation/root_observation.h"

namespace xiaqi {
namespace {
torch::nn::Conv2d convolution(int in, int out) {
    return torch::nn::Conv2d(torch::nn::Conv2dOptions(in, out, 3).padding(1).bias(false));
}
}  // namespace

Stem::Stem(int width) : input_(register_module("input", convolution(kObservationChannels, width))) {
    for (int i = 0; i < 2; ++i) {
        auto suffix = std::to_string(i);
        residual_.emplace_back(register_module("conv_" + suffix, convolution(width, width)));
        gains_.push_back(register_parameter("norm_" + suffix, torch::ones({width})));
    }
}

torch::Tensor Stem::forward(const torch::Tensor& input) {
    auto x = input_->forward(input);
    auto convolve = [&](const torch::Tensor& input, size_t i) {
        auto channels_last = residual_[i]->forward(input).permute({0, 2, 3, 1});
        return torch::layer_norm(channels_last, {x.size(1)}, gains_[i]).permute({0, 3, 1, 2});
    };
    auto branch = torch::silu(convolve(x,0));
    return torch::silu(x + convolve(branch,1));
}

RootEncoder::RootEncoder(const ModelConfig& c) : config_(c),
    stem_(register_module("stem", std::make_shared<Stem>(c.width))),
    cls_(register_parameter("cls", torch::randn({c.width}))) {
    for (int i = 0; i < c.representation_layers; ++i) {
        layers_.push_back(register_module("layer_" + std::to_string(i), std::make_shared<TransformerLayer>(c, false)));
    }
}

torch::Tensor RootEncoder::forward(const torch::Tensor& observation) {
    if (!observation.defined() || observation.dim() != 4 || observation.size(0) < 1 ||
        observation.size(1) != kObservationChannels || !has_tengen(observation.size(2)) ||
        observation.size(3) != observation.size(2) || observation.scalar_type() != torch::kFloat32 ||
        observation.device() != cls_.device()) {
        throw std::invalid_argument("encode expects FP32 [B,18,N,N] with positive odd N on the model device");
    }
    auto board = stem_->forward(observation).flatten(2).transpose(1, 2);
    auto x = torch::cat({cls_.expand({board.size(0), 1, -1}), board}, 1);
    auto angles = board_angles(observation.size(2), config_.width / config_.heads / 4, config_.board_rope_base, x.device());
    for (auto& layer : layers_) x = layer->feed_forward(layer->self_attention(x, angles));
    return x;
}

}  // namespace xiaqi
