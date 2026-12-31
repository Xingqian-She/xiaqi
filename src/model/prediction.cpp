#include "model/model_parts.h"

namespace xiaqi {

Prediction::Prediction(const ModelConfig& c) {
    for (int i=0; i<c.prediction_layers; ++i)
        layers_.push_back(register_module("layer_"+std::to_string(i),std::make_shared<TransformerLayer>(c,true)));
}

torch::Tensor Prediction::forward(const torch::Tensor& memory, const torch::Tensor& z,
                                  const RotaryAngles& board, const RotaryAngles& queries,
                                  const RotaryAngles& latent, const torch::Tensor& visible) {
    const auto batch = memory.size(0), points = memory.size(1);
    const auto steps = queries.cosine.size(2)/points;
    auto x = memory.unsqueeze(1).expand({-1,steps,-1,-1});
    auto history = z.flatten(1,2);
    for (auto& layer : layers_) {
        // 同一窗口共享 Z 的投影。重排成 B*T 张独立棋盘后才允许全盘双向注意力。
        auto kv = layer->project_context(history,latent);
        x = layer->cross_attention(x.flatten(1,2),queries,kv,visible);
        x = layer->self_attention(x.view({batch*steps,points,-1}),board);
        x = layer->feed_forward(x).view({batch,steps,points,-1});
    }
    return x;
}

PolicyHead::PolicyHead(int width)
    : point_(register_module("point",linear_without_bias(width,1))),
      pass_(register_module("pass",linear_without_bias(width,1))) {}

torch::Tensor PolicyHead::forward(const torch::Tensor& boards) {
    auto points = point_->forward(boards.narrow(2,1,boards.size(2)-1)).squeeze(-1);
    auto pass = pass_->forward(boards.select(2,0));
    return torch::cat({points,pass},-1);
}

ValueHead::ValueHead(int width, int hidden)
    : first_(register_module("first",linear_without_bias(width,hidden))),
      second_(register_module("second",linear_without_bias(hidden,1))) {}

torch::Tensor ValueHead::forward(const torch::Tensor& cls) {
    return second_->forward(torch::silu(first_->forward(cls))).squeeze(-1).tanh();
}

}  // namespace xiaqi
