#include "model/examples/small.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <iostream>

int main() {
    using namespace xiaqi;
    torch::manual_seed(42);
    PolicyValueModel model(small_model);
    model.eval();
    c10::InferenceMode guard;
    auto board = root_observation(GoEnv({kBoard9}));
    auto memory = model.encode(torch::stack({board, board}));
    // 第一行只预测 ROOT，两个 0 均为填充。第二行实走 E5、pass。
    auto actions = torch::tensor({{0, 0}, {40, kBoard9.pass()}}, torch::kInt64);
    auto lengths = torch::tensor({0, 2}, torch::kInt64);
    auto window = model.decode(memory, actions, lengths);
    auto leaf = model.predict_leaf(memory, actions, lengths);
    std::cout << "memory " << memory.sizes() << " logits " << window.logits.sizes()
              << " value " << window.v.sizes() << '\n';
    for (int64_t row = 0; row < lengths.size(0); ++row) {
        auto depth = lengths[row].item<int64_t>();
        std::cout << "depth=" << depth << "  window=" << window.v[row][depth].item<float>()
                  << "  leaf=" << leaf.v[row][0].item<float>() << '\n';
    }
}
