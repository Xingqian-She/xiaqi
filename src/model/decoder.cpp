#include "model/model_parts.h"

namespace xiaqi {

torch::Tensor action_memory_indices(const torch::Tensor& actions, int64_t points) {
    return torch::where(actions == points, 0, actions + 1);
}

ActionInput::ActionInput(int width) : root_(register_parameter("root", torch::randn({width}))),
    projection_(register_module("projection", linear_without_bias(width, width))) {}

ActionSequence ActionInput::forward(const torch::Tensor& memory, const torch::Tensor& actions,
                                    const torch::Tensor& lengths) {
    const auto batch = memory.size(0);
    if (!actions.defined() || actions.dim() != 2 || actions.size(0) != batch || actions.scalar_type() != torch::kInt64 ||
        !lengths.defined() || lengths.sizes() != at::IntArrayRef{batch} || lengths.scalar_type() != torch::kInt64 ||
        actions.device() != memory.device() || lengths.device() != memory.device()) {
        throw std::invalid_argument("expected int64 actions[B,K] and action_lengths[B] on the model device");
    }
    const auto K = actions.size(1);
    if (((lengths < 0) | (lengths > K)).any().item<bool>()) throw std::invalid_argument("invalid action length");
    auto root = root_.expand({batch, 1, -1});
    auto indices = torch::zeros({batch, K + 1}, actions.options());
    auto sequence = torch::zeros({batch, K, root_.numel()}, memory.options());
    auto valid = torch::arange(K, actions.options()).unsqueeze(0) < lengths.unsqueeze(1);
    auto positions = valid.nonzero();
    if (positions.size(0)) {
        auto rows = positions.select(1, 0), steps = positions.select(1, 1);
        auto ids = actions.index({rows, steps});
        const auto points = memory.size(1) - 1;
        if (((ids < 0) | (ids > points)).any().item<bool>()) throw std::invalid_argument("invalid action ID");
        auto slots = action_memory_indices(ids, points);
        indices.index_put_({rows, steps + 1}, slots);
        sequence.index_put_({rows, steps}, projection_->forward(memory.index({rows, slots})));
    }
    return {torch::cat({root, sequence}, 1), indices};
}

CausalDecoder::CausalDecoder(const ModelConfig& c) : config_(c),
    input_(register_module("input", std::make_shared<ActionInput>(c.width))) {
    for (int i = 0; i < c.decoder_layers; ++i) {
        layers_.push_back(register_module("layer_" + std::to_string(i), std::make_shared<TransformerLayer>(c, true)));
    }
}

DecodedPrefix CausalDecoder::forward(const torch::Tensor& memory, int64_t board_size, const RotaryAngles& board,
                                     const torch::Tensor& actions, const torch::Tensor& lengths) {
    auto [hidden, indices] = input_->forward(memory, actions, lengths);
    auto spatial = select_angles(board, indices);
    auto self = prefix_angles_3d(board_size, indices, config_.width / config_.heads,
                                 config_.board_rope_base, config_.depth_rope_base);
    RootAttention root{memory, spatial, board};
    for (auto& layer : layers_) hidden = layer->forward(hidden, self, root);
    return {hidden, spatial};
}

}  // namespace xiaqi
