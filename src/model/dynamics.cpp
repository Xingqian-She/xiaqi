#include "model/model_parts.h"

namespace xiaqi {

ActionInput::ActionInput(int width, int tokens)
    : root_(register_parameter("root", torch::randn({width}))),
      identities_(register_parameter("identities", torch::randn({tokens,width}))),
      projection_(register_module("projection", linear_without_bias(width,width))) {}

torch::Tensor ActionInput::forward(const torch::Tensor& memory, const Prefix& prefix) {
    const auto batch = memory.size(0), count = prefix.groups()-1;
    auto root = root_.expand({batch,1,-1});
    if (!count) return root.unsqueeze(2) + identities_;
    auto slots = prefix.slots.narrow(1,1,count);
    auto selected = memory.gather(1,slots.unsqueeze(-1).expand({-1,-1,memory.size(2)}));
    auto actions = projection_->forward(selected);
    auto groups = torch::cat({root,actions},1).unsqueeze(2) + identities_;
    auto valid = torch::arange(count+1,slots.options()) <= prefix.depths.unsqueeze(1);
    return groups.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1),0);
}

torch::Tensor ActionInput::group(const torch::Tensor& memory, const torch::Tensor& rows,
                                 const torch::Tensor& slots, bool root) {
    auto input = root ? root_.expand({memory.size(0),-1}) : projection_->forward(memory.index({rows,slots}));
    return input.unsqueeze(1) + identities_;
}

Dynamics::Dynamics(const ModelConfig& c)
    : input_(register_module("input",std::make_shared<ActionInput>(c.width,c.latent_tokens))) {
    for (int i=0; i<c.dynamics_layers; ++i)
        layers_.push_back(register_module("layer_"+std::to_string(i),std::make_shared<TransformerLayer>(c,true)));
}

torch::Tensor Dynamics::root_kv(const torch::Tensor& memory, const RotaryAngles& board) {
    std::vector<torch::Tensor> layers;
    for (auto& layer : layers_) {
        auto kv = layer->project_context(memory,board);
        layers.push_back(torch::stack({kv.k,kv.v},1));
    }
    return torch::stack(layers,1);
}

static AttentionKV context_at(const torch::Tensor& cross, int64_t layer) {
    auto both = cross.select(1,layer);
    return {both.select(1,0),both.select(1,1)};
}

torch::Tensor Dynamics::forward(const torch::Tensor& memory, const Prefix& prefix,
                                const PositionTable& positions, const RotaryAngles& latent,
                                const torch::Tensor& cross) {
    auto x = input_->forward(memory,prefix).flatten(1,2);
    auto spatial = select_angles(positions.board,prefix.slots.repeat_interleave(positions.tokens,1));
    auto visible = group_mask(prefix,positions.tokens,positions.tokens);
    for (size_t i=0; i<layers_.size(); ++i) {
        auto& layer = layers_[i];
        x = layer->self_attention(x,latent,visible);
        auto context = cross.defined() ? context_at(cross,i) : layer->project_context(memory,positions.board);
        x = layer->cross_attention(x,spatial,context);
        x = layer->feed_forward(x);
    }
    return x.unflatten(1,{prefix.groups(),positions.tokens});
}

torch::Tensor Dynamics::append(const torch::Tensor& memory, const Prefix& prefix,
                               const PositionTable& positions, const RotaryAngles& latent,
                               const torch::Tensor& cross, torch::Tensor window,
                               const torch::Tensor& rows, const torch::Tensor& visible) {
    const auto& depths = prefix.depths;
    auto slots = prefix.slots.index({rows,depths});
    auto x = input_->group(memory,rows,slots,prefix.groups()==1);
    auto spatial = select_angles(positions.board,slots.unsqueeze(1));
    auto current = [&](const torch::Tensor& table) {
        return table.squeeze(1).unflatten(1,{prefix.groups(),positions.tokens}).index({rows,depths}).unsqueeze(1);
    };
    RotaryAngles angles{current(latent.cosine),current(latent.sine)};
    for (size_t i=0; i<layers_.size(); ++i) {
        auto& layer = layers_[i];
        x = layer->append_group(x,angles,window.select(2,i),rows,depths,visible);
        x = layer->cross_attention(x,spatial,context_at(cross,i));
        x = layer->feed_forward(x);
    }
    return x;
}

}  // namespace xiaqi
