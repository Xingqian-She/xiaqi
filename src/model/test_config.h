#pragma once
#include "model/model.h"

namespace xiaqi::test_model {
inline ModelConfig small() {
    return {.width = 32, .heads = 4, .ffn_width = 64, .encoder_layers = 2, .decoder_layers = 2,
            .board_rope_base = 100, .depth_rope_base = 256};
}
}  // namespace xiaqi::test_model
