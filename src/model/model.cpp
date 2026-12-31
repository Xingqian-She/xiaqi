#include "model/model_parts.h"
#include <cmath>

namespace xiaqi {

void ModelConfig::validate() const {
    if (width < 1 || heads < 1 || width % heads || width / heads < 8 || (width / heads) % 4)
        throw std::invalid_argument("model.width / model.heads must be an integral multiple of 4 and at least 8");
    if (ffn_width < 1) throw std::invalid_argument("model.ffn_width must be positive");
    if (representation_layers < 1) throw std::invalid_argument("model.representation_layers must be positive");
    if (dynamics_layers < 1) throw std::invalid_argument("model.dynamics_layers must be positive");
    if (prediction_layers < 1) throw std::invalid_argument("model.prediction_layers must be positive");
    if (latent_tokens < 1) throw std::invalid_argument("model.latent_tokens must be positive");
    if (value_hidden_dim < 1) throw std::invalid_argument("model.value_hidden_dim must be positive");
    if (!std::isfinite(board_rope_base) || board_rope_base <= 0)
        throw std::invalid_argument("model.board_rope_base must be finite and positive");
    if (!std::isfinite(depth_rope_base) || depth_rope_base <= 0)
        throw std::invalid_argument("model.depth_rope_base must be finite and positive");
    if (!std::isfinite(layer_scale)) throw std::invalid_argument("model.layer_scale must be finite");
}

PolicyValueModel::PolicyValueModel(ModelConfig config) : config_(config) {
    config.validate();
    representation_ = register_module("representation",std::make_shared<RootEncoder>(config));
    dynamics_ = register_module("dynamics",std::make_shared<Dynamics>(config));
    prediction_ = register_module("prediction",std::make_shared<Prediction>(config));
    policy_ = register_module("policy",std::make_shared<PolicyHead>(config.width));
    value_ = register_module("value",std::make_shared<ValueHead>(config.width,config.value_hidden_dim));
}

torch::Device PolicyValueModel::device() const { return representation_->device(); }

torch::Tensor PolicyValueModel::encode(const torch::Tensor& observation) {
    return representation_->forward(observation);
}

int64_t PolicyValueModel::check_memory(const torch::Tensor& memory) const {
    if (!memory.defined() || memory.dim() != 3 || memory.size(0) < 1 || memory.size(1) < 2 ||
        memory.size(2) != config_.width || memory.scalar_type() != torch::kFloat32 || memory.device() != device()) {
        throw std::invalid_argument("expected FP32 root memory [B,1+N*N,D] on the model device");
    }
    auto points = memory.size(1) - 1;
    auto side = static_cast<int64_t>(std::sqrt(static_cast<double>(points)));
    if (!has_tengen(side) || side * side != points) {
        throw std::invalid_argument("root memory must contain CLS and a positive odd square board");
    }
    return side;
}

ModelOutput PolicyValueModel::decode(const torch::Tensor& memory, const torch::Tensor& actions,
                                     const torch::Tensor& action_lengths) {
    return full_prefix(memory,actions,action_lengths,ReadPositions::Window);
}

ModelOutput PolicyValueModel::predict_leaf(const torch::Tensor& memory, const torch::Tensor& actions,
                                           const torch::Tensor& action_lengths) {
    return full_prefix(memory,actions,action_lengths,ReadPositions::Leaf);
}

ModelOutput PolicyValueModel::full_prefix(const torch::Tensor& memory, const torch::Tensor& actions,
                                          const torch::Tensor& lengths, ReadPositions read) {
    const auto side = check_memory(memory);
    auto prefix = checked_prefix(memory,actions,lengths);
    PositionTable positions(config_,side,prefix.groups()-1,device());
    auto latent = positions.latent_angles(prefix.slots);
    auto z = dynamics_->forward(memory,prefix,positions,latent);
    const bool leaf = read == ReadPositions::Leaf;
    auto queries = leaf ? positions.leaf_queries(prefix.depths) : positions.board_queries(prefix.groups());
    auto visible = leaf ? leaf_mask(prefix,positions.tokens) : group_mask(prefix,memory.size(1),positions.tokens);
    return readout(memory,z,positions.board,queries,latent,visible);
}

ModelOutput PolicyValueModel::readout(const torch::Tensor& memory, const torch::Tensor& z,
                                      const RotaryAngles& board, const RotaryAngles& queries,
                                      const RotaryAngles& latent, const torch::Tensor& visible) {
    auto boards = prediction_->forward(memory,z,board,queries,latent,visible);
    return {policy_->forward(boards),value_->forward(boards.select(2,0))};
}

ModelOutput PolicyValueModel::forward(const torch::Tensor& observation, const torch::Tensor& actions,
                                      const torch::Tensor& action_lengths) {
    return decode(encode(observation), actions, action_lengths);
}

}  // namespace xiaqi
