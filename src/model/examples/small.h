#pragma once

#include "model/model.h"

// 仅供可运行示例使用。改这些值即可观察规格对张量和缓存的影响。
inline constexpr xiaqi::ModelConfig small_model{
    .width = 32, .heads = 4, .ffn_width = 64, .representation_layers = 2,
    .dynamics_layers = 2, .prediction_layers = 2, .latent_tokens = 2,
    .value_hidden_dim = 16, .board_rope_base = 100, .depth_rope_base = 256
};
