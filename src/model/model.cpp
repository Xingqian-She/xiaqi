#include "model/model_parts.h"
#include <cmath>

namespace xiaqi {

void ModelConfig::validate() const {
    if (width < 1 || heads < 1 || width % heads || width / heads < 8 || (width / heads) % 4 || ffn_width < 1 ||
        encoder_layers < 1 || decoder_layers < 1 || !std::isfinite(board_rope_base) || board_rope_base <= 0 ||
        !std::isfinite(depth_rope_base) || depth_rope_base <= 0 || !std::isfinite(layer_scale)) {
        throw std::invalid_argument("invalid MuZero dimensions, RoPE base or LayerScale");
    }
}

PredictionHead::PredictionHead(int width, int output, double initial_scale)
    : first_(register_module("first", linear_without_bias(width, width))),
      second_(register_module("second", linear_without_bias(width, output))) {
    torch::NoGradGuard guard;
    second_->weight.mul_(initial_scale);
}

torch::Tensor PredictionHead::forward(const torch::Tensor& hidden) {
    return second_->forward(torch::silu(first_->forward(hidden)));
}

MuZeroModel::MuZeroModel(ModelConfig config) : config_(config) {
    config.validate();
    encoder_ = register_module("encoder", std::make_shared<RootEncoder>(config));
    decoder_ = register_module("decoder", std::make_shared<CausalDecoder>(config));
    policy_ = register_module("policy", std::make_shared<SpatialPolicyHead>(config));
    value_ = register_module("value", std::make_shared<PredictionHead>(config.width, 1));
    score_ = register_module("score", std::make_shared<PredictionHead>(config.width, 2, .01));
    belief_ = register_module("belief", std::make_shared<ScoreBelief>(config.width));
}

torch::Device MuZeroModel::device() const { return encoder_->device(); }

torch::Tensor MuZeroModel::encode(const torch::Tensor& observation) { return encoder_->forward(observation); }

PreparedRoot MuZeroModel::prepare_root(const torch::Tensor& memory) {
    if (!memory.defined() || memory.dim() != 3 || memory.size(0) < 1 || memory.size(1) < 2 ||
        memory.size(2) != config_.width || memory.scalar_type() != torch::kFloat32 || memory.device() != device()) {
        throw std::invalid_argument("expected FP32 root memory [B,1+N*N,D] on the model device");
    }
    auto points = memory.size(1) - 1;
    auto side = static_cast<int64_t>(std::sqrt(static_cast<double>(points)));
    if (side % 2 == 0 || side * side != points) {
        throw std::invalid_argument("root memory must contain CLS and a positive odd square board");
    }
    PreparedRoot root;
    root.board_size_ = side;
    root.memory_ = memory;
    root.board_angles_ = board_angles(side, config_.width / config_.heads / 4, config_.board_rope_base, device());
    root.policy_keys_ = policy_->prepare_keys(memory, root.board_angles_);
    root.owner_ = policy_;
    return root;
}

ModelOutput MuZeroModel::decode(const torch::Tensor& memory, const torch::Tensor& actions,
                                const torch::Tensor& action_lengths) {
    return decode(prepare_root(memory), actions, action_lengths);
}

ModelOutput MuZeroModel::decode(const PreparedRoot& root, const torch::Tensor& actions,
                                const torch::Tensor& action_lengths) {
    if (root.owner_.lock() != policy_ || root.memory_.device() != device()) {
        throw std::invalid_argument("prepared root belongs to a different model or device");
    }
    auto prefix = decoder_->forward(root.memory_, root.board_size_, root.board_angles_, actions, action_lengths);
    return readout(prefix.hidden, prefix.query_angles, root.policy_keys_);
}

ModelOutput MuZeroModel::readout(const torch::Tensor& hidden, const RotaryAngles& spatial, const torch::Tensor& keys) {
    const auto scale = 2. * std::sqrt(double(keys.size(1)-1));
    auto stats = score_->forward(hidden);
    return {hidden, policy_->forward({hidden,spatial}, keys), value_->forward(hidden).squeeze(-1).tanh(),
            scale * stats.select(-1,0), scale * torch::softplus(stats.select(-1,1))};
}

ModelOutput MuZeroModel::forward(const torch::Tensor& observation, const torch::Tensor& actions,
                                 const torch::Tensor& action_lengths) {
    return decode(encode(observation), actions, action_lengths);
}

}  // namespace xiaqi
