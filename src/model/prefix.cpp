#include "model/prefix.h"

namespace xiaqi {

PositionTable::PositionTable(const ModelConfig& c, int64_t side, int64_t max_depth, torch::Device device)
    : board(board_angles(side, c.width/c.heads/4, c.board_rope_base, device)),
      timed(board_depth_angles(side, max_depth+1, c.width/c.heads, c.board_rope_base, c.depth_rope_base, device)),
      tokens(c.latent_tokens) {}

RotaryAngles PositionTable::latent_angles(const torch::Tensor& slots) const {
    auto depths = torch::arange(slots.size(1),slots.options());
    auto select = [&](const torch::Tensor& table) {
        return table.index({depths,slots}).repeat_interleave(tokens,1).unsqueeze(1);
    };
    return {select(timed.cosine),select(timed.sine)};
}

RotaryAngles PositionTable::board_queries(int64_t groups) const {
    auto flatten = [&](const torch::Tensor& table) {
        return table.narrow(0,0,groups).flatten(0,1).unsqueeze(0).unsqueeze(0);
    };
    return {flatten(timed.cosine),flatten(timed.sine)};
}

RotaryAngles PositionTable::leaf_queries(const torch::Tensor& depths) const {
    return {timed.cosine.index_select(0,depths).unsqueeze(1),timed.sine.index_select(0,depths).unsqueeze(1)};
}

Prefix checked_prefix(const torch::Tensor& memory, const torch::Tensor& actions, const torch::Tensor& lengths) {
    const auto batch = memory.size(0);
    if (!actions.defined() || actions.dim() != 2 || actions.size(0) != batch || actions.scalar_type() != torch::kInt64 ||
        !lengths.defined() || lengths.sizes() != at::IntArrayRef{batch} || lengths.scalar_type() != torch::kInt64 ||
        actions.device() != memory.device() || lengths.device() != memory.device())
        throw std::invalid_argument("expected int64 actions[B,K] and action_lengths[B] on the model device");
    const auto k = actions.size(1), points = memory.size(1)-1;
    auto valid = torch::arange(k, actions.options()).unsqueeze(0) < lengths.unsqueeze(1);
    auto bad_length = (lengths < 0) | (lengths > k);
    auto bad_action = valid & ((actions < 0) | (actions > points));
    if ((bad_length.any() | bad_action.any()).item<bool>())
        throw std::invalid_argument("invalid action length or action ID within prefix");
    auto slots = torch::where(valid & (actions != points), actions+1, 0);
    return {torch::cat({torch::zeros({batch,1},actions.options()),slots},1), lengths};
}

torch::Tensor leaf_mask(const Prefix& prefix, int64_t tokens) {
    auto keys = torch::arange(prefix.groups()*tokens,prefix.depths.options());
    return (keys < (prefix.depths+1).view({-1,1,1,1})*tokens);
}

torch::Tensor group_mask(const Prefix& prefix, int64_t rows_per_group, int64_t tokens) {
    auto ends = (torch::arange(prefix.groups(),prefix.depths.options())+1)*tokens;
    auto keys = torch::arange(prefix.groups()*tokens,prefix.depths.options());
    auto causal = keys < ends.repeat_interleave(rows_per_group).unsqueeze(1);
    return causal & leaf_mask(prefix,tokens);
}

}  // namespace xiaqi
