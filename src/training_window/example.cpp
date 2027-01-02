#include "training_window/training_window.h"
#include <iostream>

int main() {
    const auto game = xiaqi::replay_game({
        .game_id = 1, .rules = {xiaqi::kBoard9}, .move_count = 4, .black_result = -1,
        .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"});
    const auto window = xiaqi::make_training_window(game, 2, 3);
    std::cout << window.action_length << ' ' << window.policy_target[0][81].item<float>() << '\n';
    for (int64_t t = 0; t < window.policy_mask.size(0); ++t) {
        std::cout << "t=" << t << "  policy=" << window.policy_mask[t].item<bool>()
                  << "  value=" << window.value_mask[t].item<bool>()
                  << "  target=" << window.value_target[t].item<float>() << '\n';
    }
}
