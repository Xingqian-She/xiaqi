#include "model/search_inference.h"
#include "model/test_config.h"
#include "go_env/go_action.h"
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/core/InferenceMode.h>
#include <catch2/catch_test_macros.hpp>
#include <array>

namespace xiaqi {
namespace {
void same_last(const ModelOutput& out, int row, const ModelOutput& reference) {
    for (auto field : {&ModelOutput::hidden,&ModelOutput::logits,&ModelOutput::v,&ModelOutput::d}) {
        auto actual = (out.*field)[row][0];
        auto expected = (reference.*field)[0][-1];
        CAPTURE((actual-expected).abs().max().item<float>());
        REQUIRE(torch::allclose(actual,expected,1e-4,1e-5));
    }
}

void check_mask(torch::Device device) {
    auto depths = torch::tensor({1,5},torch::kInt64).to(device);
    auto visible = visible_prefix_keys(depths,6);
    auto q = torch::ones({2,1,1,8}).to(device);
    auto k = torch::zeros({2,1,6,8}).to(device);
    auto v = torch::arange(1.,12.,2.).to(device).view({1,1,6,1}).expand({2,1,6,8}).clone();
    auto read = [&] { return at::scaled_dot_product_attention(q,k,v,visible,0.,false).select(3,0).reshape({2}).cpu(); };
    auto expected = torch::tensor({2.f,6.f});
    REQUIRE(torch::allclose(read(),expected));
    k[0].narrow(1,2,4).fill_(100);
    v[0].narrow(1,2,4).fill_(10000);
    REQUIRE(torch::allclose(read(),expected));
    v[0][0][1].fill_(7);
    REQUIRE(torch::allclose(read(),torch::tensor({4.f,6.f})));
}

void check_branches(torch::Device device) {
    c10::InferenceMode guard;
    torch::manual_seed(73);
    MuZeroModel model(test_model::small());
    model.to(device);
    auto obs = torch::randn({2,18,9,9}).to(device);
    auto reference = [&](int slot, std::span<const int> actions) {
        auto ids = torch::tensor(std::vector<int64_t>(actions.begin(),actions.end()),torch::kInt64).to(device);
        return model.forward(obs[slot].unsqueeze(0),ids.unsqueeze(0),torch::full({1},ids.numel(),ids.options()));
    };
    for (bool cached : {false,true}) {
        SearchInference arena(model,9,2,10,5,cached);
        for (bool reverse : {false,true}) {
            auto roots = arena.prepare(std::array{0,1},obs);
            auto a = roots.handles[0], b = roots.handles[1];
            same_last(roots.predictions,0,reference(0,{}));
            same_last(roots.predictions,1,reference(1,{}));
            int left = reverse ? kPass : 0, right = reverse ? 0 : kPass;
            auto branch = [&](InferenceRoot handle, std::vector<int> actions, std::vector<int64_t> parents, int id) {
                auto out = arena.evaluate(std::array{BranchInput{handle,actions,parents,id}});
                same_last(out,0,reference(handle.slot,actions));
            };
            branch(a,{left},{0},1);
            branch(a,{right},{0},2);
            branch(a,{right,0},{0,2},3);
            branch(a,{left,left},{0,1},4);
            branch(a,{left,left,40},{0,1,4},5);
            branch(a,{left,left,40,80},{0,1,4,5},6);
            std::array deep{left,left,40,80,kPass};
            std::array shallow{kPass};
            std::array<int64_t,5> path{0,1,4,5,6};
            std::array<int64_t,1> parent{0};
            auto mixed = arena.evaluate(std::array{BranchInput{b,shallow,parent,1},BranchInput{a,deep,path,7}});
            same_last(mixed,0,reference(1,shallow));
            same_last(mixed,1,reference(0,deep));
            arena.release(a);
            auto next = arena.prepare(std::array{0},obs[1].unsqueeze(0));
            same_last(next.predictions,0,reference(1,{}));
            CHECK_THROWS(arena.evaluate(std::array{BranchInput{a,shallow,parent,1}}));
            branch(b,{kPass,0},{0,1},2);
            arena.release(next.handles[0]);
            arena.release(b);
        }
        REQUIRE(arena.prepared_roots() == 6);
        REQUIRE(arena.cache_bytes() == (cached ? 2LL*(11+82)*2*2*32*4 : 0));
    }
    check_mask(device);
}
TEST_CASE("mixed length slots and sibling appends match complete prefixes on CPU") { check_branches(torch::kCPU); }
TEST_CASE("mixed length slots and sibling appends match complete prefixes on CUDA") { check_branches(torch::kCUDA); }
}  // namespace
}  // namespace xiaqi
