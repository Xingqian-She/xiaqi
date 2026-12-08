#include "model/model_parts.h"
#include "go_env/go_action.h"
#include <cmath>

namespace xiaqi {

void ModelConfig::validate() const {
    if (width < 1 || heads < 1 || width % heads || (width / heads) % 4 || ffn_width < 1 ||
        encoder_layers < 1 || decoder_layers < 1 || !std::isfinite(board_rope_base) || board_rope_base <= 0 ||
        !std::isfinite(depth_rope_base) || depth_rope_base <= 0 || !std::isfinite(layer_scale)) {
        throw std::invalid_argument("invalid MuZero dimensions, RoPE base or LayerScale");
    }
}

PredictionHead::PredictionHead(int width, int output)
    : first_(register_module("first", linear_without_bias(width, width))),
      second_(register_module("second", linear_without_bias(width, output))) {}

torch::Tensor PredictionHead::forward(const torch::Tensor& hidden) {
    return second_->forward(torch::silu(first_->forward(hidden)));
}

MuZeroModel::MuZeroModel(ModelConfig config) : config_(config) {
    config.validate();
    encoder_ = register_module("encoder", std::make_shared<RootEncoder>(config));
    decoder_ = register_module("decoder", std::make_shared<CausalDecoder>(config));
    policy_ = register_module("policy", std::make_shared<PredictionHead>(config.width, kActionCount));
    value_ = register_module("value", std::make_shared<PredictionHead>(config.width, 1));
    score_ = register_module("score", std::make_shared<PredictionHead>(config.width, 1));
}

torch::Device MuZeroModel::device() const { return encoder_->device(); }

torch::Tensor MuZeroModel::encode(const torch::Tensor& observation) { return encoder_->forward(observation); }

ModelOutput MuZeroModel::decode(const torch::Tensor& memory, const torch::Tensor& actions,
                                const torch::Tensor& action_lengths) {
    auto hidden = decoder_->forward(memory, actions, action_lengths);
    return {hidden, policy_->forward(hidden), value_->forward(hidden).squeeze(-1).tanh(),
            score_->forward(hidden).squeeze(-1)};
}

ModelOutput MuZeroModel::forward(const torch::Tensor& observation, const torch::Tensor& actions,
                                 const torch::Tensor& action_lengths) {
    return decode(encode(observation), actions, action_lengths);
}

}  // namespace xiaqi
