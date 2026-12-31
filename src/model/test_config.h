#pragma once
#include "model/model.h"

namespace xiaqi::test_model {
inline ModelConfig small() {
    return {.width = 32, .heads = 4, .ffn_width = 64, .representation_layers = 2,
            .dynamics_layers = 2, .prediction_layers = 2, .latent_tokens = 2, .value_hidden_dim = 16,
            .board_rope_base = 100, .depth_rope_base = 256};
}
}  // namespace xiaqi::test_model
