#include "model/model_parts.h"
#include "go_env/go_action.h"

namespace xiaqi {

ActionInput::ActionInput(int width) : root_(register_parameter("root", torch::randn({width}))),
    embedding_(register_module("embedding", torch::nn::Embedding(kActionCount, width))),
    projection_(register_module("projection", linear_without_bias(width, width))) {}

torch::Tensor ActionInput::forward(const torch::Tensor& memory, const torch::Tensor& actions,
                                   const torch::Tensor& lengths) {
    if (!memory.defined() || memory.dim() != 3 || memory.size(0) < 1 || memory.size(1) != 1 + kBoardPoints ||
        memory.size(2) != root_.numel() || memory.scalar_type() != torch::kFloat32 || memory.device() != root_.device()) {
        throw std::invalid_argument("decode expects FP32 root memory [B,82,D] on the model device");
    }
    const auto batch = memory.size(0);
    if (!actions.defined() || actions.dim() != 2 || actions.size(0) != batch || actions.scalar_type() != torch::kInt64 ||
        !lengths.defined() || lengths.sizes() != at::IntArrayRef{batch} || lengths.scalar_type() != torch::kInt64 ||
        actions.device() != memory.device() || lengths.device() != memory.device()) {
        throw std::invalid_argument("expected int64 actions[B,K] and action_lengths[B] on the model device");
    }
    const auto K = actions.size(1);
    if (((lengths < 0) | (lengths > K)).any().item<bool>()) throw std::invalid_argument("invalid action length");
    auto root = root_.expand({batch, 1, -1});
    if (!K) return root;
    auto valid = torch::arange(K, actions.options()).unsqueeze(0) < lengths.unsqueeze(1);
    auto positions = valid.nonzero();
    auto ids = actions.masked_select(valid);
    if (((ids < 0) | (ids >= kActionCount)).any().item<bool>()) throw std::invalid_argument("invalid action ID");
    auto sequence = torch::zeros({batch, K, root_.numel()}, memory.options());
    if (ids.numel()) {
        auto embeddings = embedding_->forward(ids);
        auto stones = (ids != kPass).nonzero().flatten();
        if (stones.numel()) {
            auto rows = positions.select(1, 0).index_select(0, stones);
            auto points = ids.index_select(0, stones) + 1;
            embeddings = embeddings.index_add(0, stones, projection_->forward(memory.index({rows, points})));
        }
        sequence.index_put_({positions.select(1, 0), positions.select(1, 1)}, embeddings);
    }
    return torch::cat({root, sequence}, 1);
}

CausalDecoder::CausalDecoder(const ModelConfig& c) : config_(c),
    input_(register_module("input", std::make_shared<ActionInput>(c.width))) {
    for (int i = 0; i < c.decoder_layers; ++i) {
        layers_.push_back(register_module("layer_" + std::to_string(i), std::make_shared<TransformerLayer>(c, true)));
    }
}

torch::Tensor CausalDecoder::forward(const torch::Tensor& memory, const torch::Tensor& actions,
                                     const torch::Tensor& lengths) {
    auto x = input_->forward(memory, actions, lengths);
    auto angles = depth_angles(x.size(1), config_.width / config_.heads, config_.depth_rope_base, x.device());
    for (auto& layer : layers_) x = layer->forward(x, angles, memory);
    return x;
}

}  // namespace xiaqi
