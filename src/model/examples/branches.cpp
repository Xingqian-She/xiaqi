#include "model/examples/small.h"
#include "model/search_inference.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <array>
#include <iostream>

int main() {
    using namespace xiaqi;
    torch::manual_seed(42);
    PolicyValueModel model(small_model);
    model.eval();
    c10::InferenceMode guard;
    auto observation = root_observation(GoEnv({kBoard9})).unsqueeze(0);
    auto d4 = kBoard9.parse_gtp_vertex("D4").value();
    for (auto mode : {CacheMode::FullPrefix, CacheMode::Branch}) {
        SearchInference search(model, 9, 1, 3, 5, mode);
        auto memory = search.encode(observation);
        auto root = search.prepare_encoded(std::array{0}, memory).handles.front();

        // ROOT 编号 0，D4 编号 1。两个子节点都有同一条祖先链。
        std::array<int, 1> first{d4};
        std::array<int64_t, 1> parent{0};
        search.evaluate_segment(std::array{BranchInput{root, first, parent, 1}}, memory);
        std::array<int64_t, 2> ancestors{0, 1};
        int64_t node = 2;
        for (auto move : {"F6", "C6"}) {
            std::array suffix{d4, kBoard9.parse_gtp_vertex(move).value()};
            auto leaf = search.evaluate_segment(std::array{BranchInput{root, suffix, ancestors, node}}, memory);
            std::cout << "D4 " << move << "  v=" << leaf.v.item<float>() << '\n';
            ++node;
        }
        std::cout << (mode == CacheMode::Branch ? "branch_a" : "full_prefix")
                  << "  groups=" << search.stats().dynamics_groups
                  << "  predictions=" << search.stats().prediction.samples << '\n';
        search.release(root);
    }
}
