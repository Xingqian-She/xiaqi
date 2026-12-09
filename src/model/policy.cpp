#include "model/model_parts.h"
#include <cmath>

namespace xiaqi {

SpatialPolicyHead::SpatialPolicyHead(const ModelConfig& c) : heads_(c.heads),
    q_(register_module("q", linear_without_bias(c.width, c.width))),
    k_(register_module("k", linear_without_bias(c.width, c.width))),
    // softplus 的逆给出有效增益 1，对所有动作和头共用。
    gain_raw_(register_parameter("gain_raw", torch::full({}, std::log(std::expm1(1.)), torch::kFloat32))) {}

torch::Tensor SpatialPolicyHead::prepare_keys(const torch::Tensor& memory, const RotaryAngles& board) {
    auto heads = normalized_rotary_heads(k_->forward(memory), heads_, board);
    auto keys = heads.transpose(1, 2).flatten(2) * torch::softplus(gain_raw_);
    auto ids = torch::arange(memory.size(1), memory.options().dtype(torch::kInt64));
    return keys.index_select(1, action_memory_indices(ids, memory.size(1) - 1));
}

torch::Tensor SpatialPolicyHead::forward(const DecodedPrefix& prefix, const torch::Tensor& keys) {
    auto heads = normalized_rotary_heads(q_->forward(prefix.hidden), heads_, prefix.query_angles);
    auto query = heads.transpose(1, 2).flatten(2);
    return query.matmul(keys.transpose(1, 2)) / std::sqrt(query.size(-1));
}

}  // namespace xiaqi
