#include "model/search_inference.h"
#include "model/test_config.h"
#include "go_env/go_action.h"
#include "go_observation/root_observation.h"
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/core/InferenceMode.h>
#include <catch2/catch_test_macros.hpp>
#include <array>

namespace xiaqi {
namespace {
void same_last(const ModelOutput& out, int row, const ModelOutput& reference) {
    for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
        auto actual = (out.*field)[row][0];
        auto expected = (reference.*field)[0][-1];
        CAPTURE((actual-expected).abs().max().item<float>());
        REQUIRE(torch::allclose(actual,expected,1e-4,1e-5));
    }
}

void check_mask(torch::Device device) {
    auto depths = torch::tensor({0,2},torch::kInt64).to(device);
    auto visible = leaf_mask({torch::zeros({2,3},depths.options()),depths},2);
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

void check_branches(PolicyValueModel& model, BoardSize size) {
    const auto device = model.device();
    const int n = size.side(), corner = size.points()-1;
    auto obs = torch::randn({2,18,n,n}).to(device);
    auto reference = [&](int slot, std::span<const int> actions) {
        auto ids = torch::tensor(std::vector<int64_t>(actions.begin(),actions.end()),torch::kInt64).to(device);
        return model.forward(obs[slot].unsqueeze(0),ids.unsqueeze(0),torch::full({1},ids.numel(),ids.options()));
    };
    for (auto mode : {CacheMode::FullPrefix,CacheMode::RootProjection,CacheMode::Branch}) {
        SearchInference arena(model,n,2,10,5,mode);
        REQUIRE(arena.cache_budget().actual == mode);
        for (bool reverse : {false,true}) {
            auto memory = arena.encode(obs);
            auto roots = arena.prepare_encoded(std::array{0,1},memory);
            auto a = roots.handles[0], b = roots.handles[1];
            same_last(roots.predictions,0,reference(0,{}));
            same_last(roots.predictions,1,reference(1,{}));
            int left = reverse ? size.pass() : 0, right = reverse ? 0 : size.pass();
            auto branch = [&](InferenceRoot handle, std::vector<int> actions, std::vector<int64_t> parents, int id) {
                auto out = arena.evaluate_segment(std::array{BranchInput{handle,actions,parents,id}},
                                                  memory.narrow(0,handle.slot,1));
                same_last(out,0,reference(handle.slot,actions));
            };
            branch(a,{left},{0},1);
            branch(a,{right},{0},2);
            // 同段的兄弟节点也不可互换。失败后原编号仍可提交。
            std::array wrong{right,0};
            std::array<int64_t,2> wrong_path{0,1};
            CHECK_THROWS_AS(arena.evaluate_segment(std::array{BranchInput{a,wrong,wrong_path,3}},
                                                   memory.narrow(0,0,1)),std::invalid_argument);
            branch(a,{right,0},{0,2},3);
            std::array<int64_t,2> skipped{0,3};
            CHECK_THROWS_AS(arena.evaluate_segment(std::array{BranchInput{a,wrong,skipped,4}},
                                                   memory.narrow(0,0,1)),std::invalid_argument);
            branch(a,{left,left},{0,1},4);
            branch(a,{left,left,40},{0,1,4},5);
            branch(a,{left,left,40,corner},{0,1,4,5},6);
            std::array deep{left,left,40,corner,size.pass()};
            std::array shallow{size.pass()};
            std::array<int64_t,5> path{0,1,4,5,6};
            std::array<int64_t,1> parent{0};
            CHECK_THROWS_AS(arena.evaluate_segment(std::array{BranchInput{a,shallow,parent,7},
                                                              BranchInput{a,deep,path,8}},memory),std::invalid_argument);
            auto mixed = arena.evaluate_segment(std::array{BranchInput{b,shallow,parent,1},BranchInput{a,deep,path,7}},
                                                memory.flip({0}));
            same_last(mixed,0,reference(1,shallow));
            same_last(mixed,1,reference(0,deep));
            arena.release(a);
            auto next = arena.prepare_encoded(std::array{0},memory.narrow(0,1,1));
            same_last(next.predictions,0,reference(1,{}));
            CHECK_THROWS(arena.evaluate_segment(std::array{BranchInput{a,shallow,parent,1}},memory.narrow(0,0,1)));
            branch(b,{size.pass(),0},{0,1},2);
            // 同一编号 81 在 9 路是 pass，在其余尺寸是普通点。
            if (size.pass() != 81) branch(b,{81},{0},3);
            arena.release(next.handles[0]);
            arena.release(b);
        }
        REQUIRE(arena.prepared_roots() == 6);
        const auto real = mode == CacheMode::FullPrefix ? 0 : 2LL*size.action_count()*2*2*32*4;
        const auto nodes = mode == CacheMode::Branch ? 2LL*11*2*32*4*(2*2+1) : 0;
        REQUIRE(arena.cache_bytes() == real+nodes);
    }
}

void check_segments(PolicyValueModel& model, BoardSize size) {
    const int corner = size.points()-1;
    GoEnv black({size}), white({size});
    REQUIRE(white.play(size.points()/2));
    auto initial = torch::stack({root_observation(black),root_observation(white)}).to(model.device());
    for (auto a : {0,1,size.pass(),size.side(),size.pass()}) REQUIRE(black.play(a));
    for (auto a : {corner,size.pass(),corner-1,size.pass(),corner-2}) REQUIRE(white.play(a));
    auto boundary = torch::stack({root_observation(black),root_observation(white)}).to(model.device());
    auto reference = [&](const torch::Tensor& obs, int row, std::vector<int64_t> actions) {
        auto ids = torch::tensor(actions,torch::kInt64).to(model.device()).unsqueeze(0);
        return model.forward(obs[row].unsqueeze(0),ids,torch::full({1},ids.size(1),ids.options()));
    };
    for (auto a : {12,13,14,15,16}) REQUIRE(white.play(a));
    auto next_boundary = root_observation(white).unsqueeze(0).to(model.device());
    for (auto mode : {CacheMode::FullPrefix,CacheMode::RootProjection,CacheMode::Branch}) {
        SearchInference arena(model,size.side(),2,20,5,mode);
        REQUIRE(arena.cache_budget().actual == mode);
        auto roots = arena.prepare_encoded(std::array{0,1},arena.encode(initial));
        auto a = roots.handles[0], b = roots.handles[1];
        auto h = arena.encode(boundary);
        auto anchors = arena.evaluate_segment(std::array{BranchInput{a,{},{},5},BranchInput{b,{},{},7}},h);
        same_last(anchors,0,reference(boundary,0,{}));
        same_last(anchors,1,reference(boundary,1,{}));
        std::array pass{size.pass()};
        std::array<int64_t,1> parent_a{5}, parent_b{7};
        std::array one{1};
        auto child = arena.evaluate_segment(std::array{BranchInput{a,one,parent_a,6}},h.narrow(0,0,1));
        same_last(child,0,reference(boundary,0,{1}));
        std::array path{1,size.pass()};
        std::array<int64_t,2> ancestors{5,6};
        auto both = arena.evaluate_segment(std::array{BranchInput{a,path,ancestors,9},BranchInput{b,pass,parent_b,8}},h);
        same_last(both,0,reference(boundary,0,{1,size.pass()}));
        same_last(both,1,reference(boundary,1,{size.pass()}));
        auto sibling = arena.evaluate_segment(std::array{BranchInput{a,pass,parent_a,10}},h.narrow(0,0,1));
        same_last(sibling,0,reference(boundary,0,{size.pass()}));
        std::array<int64_t,2> crossed{0,6};
        CHECK_THROWS(arena.evaluate_segment(std::array{BranchInput{a,path,crossed,11}},h.narrow(0,0,1)));
        // 第二个局部 ROOT 和深度 11，祖先编号仍属于同一棵树。
        auto second = arena.encode(next_boundary);
        auto second_root = arena.evaluate_segment(std::array{BranchInput{b,{},{},13}},second);
        same_last(second_root,0,reference(next_boundary,0,{}));
        std::array<int64_t,1> parent_10{13};
        auto depth_11 = arena.evaluate_segment(std::array{BranchInput{b,pass,parent_10,14}},second);
        same_last(depth_11,0,reference(next_boundary,0,{size.pass()}));
        // 另一分段仍可按原祖先读取。
        auto older = arena.evaluate_segment(std::array{BranchInput{b,one,parent_b,15}},h.narrow(0,1,1));
        same_last(older,0,reference(boundary,1,{1}));
        arena.release(a);
        CHECK_THROWS(arena.evaluate_segment(std::array{BranchInput{a,one,parent_a,11}},h.narrow(0,0,1)));
    }
}

TEST_CASE("D4 F6 and D4 C6 share their parent and read exactly four boards") {
    c10::InferenceMode guard;
    torch::manual_seed(313);
    PolicyValueModel model(test_model::small());
    auto obs = root_observation(GoEnv({kBoard9})).unsqueeze(0);
    for (auto mode : {CacheMode::FullPrefix,CacheMode::RootProjection,CacheMode::Branch}) {
        SearchInference arena(model,9,1,5,5,mode);
        auto memory = arena.encode(obs);
        auto roots = arena.prepare_encoded(std::array{0},memory);
        auto root = roots.handles.front();
        const int first = kBoard9.parse_gtp_vertex("D4").value();
        std::array d4{first};
        std::array f6{first,kBoard9.parse_gtp_vertex("F6").value()};
        std::array c6{first,kBoard9.parse_gtp_vertex("C6").value()};
        std::array<int64_t,1> start{0};
        std::array<int64_t,2> path{0,1}, gap{0,2};
        auto leaf = [&](auto actions, auto parents, int node) {
            return arena.evaluate_segment(std::array{BranchInput{root,actions,parents,node}},memory);
        };
        leaf(d4,start,1);
        // 2 号是规则终局，没有可读的状态。越界、重复或跳错父链都不能影响下一次合法写入。
        auto left = leaf(f6,path,3);
        CHECK_THROWS_AS(leaf(c6,gap,4),std::invalid_argument);
        CHECK_THROWS_AS(leaf(c6,path,3),std::invalid_argument);
        CHECK_THROWS_AS(leaf(c6,path,6),std::invalid_argument);
        CHECK_THROWS_AS(arena.snapshot(root,2),std::invalid_argument);
        CHECK_THROWS_AS(arena.snapshot(root,4),std::invalid_argument);
        if (mode == CacheMode::Branch) {
            auto snapshot = arena.snapshot(root,1);
            snapshot.self_kv.zero_();
            snapshot.z.zero_();
            REQUIRE(arena.snapshot(root,1).z.abs().max().item<float>() > 0);
        } else {
            CHECK_THROWS_AS(arena.snapshot(root,1),std::invalid_argument);
        }
        auto right = leaf(c6,path,4);
        auto expected = model.forward(obs,torch::tensor({{30,47}},torch::kInt64),torch::tensor({2},torch::kInt64));
        same_last(right,0,expected);
        REQUIRE_FALSE(torch::allclose(left.logits,right.logits));
        const auto& stats = arena.stats();
        CHECK(stats.dynamics_groups == (mode == CacheMode::Branch ? 4 : 9));
        CHECK(stats.prediction.samples == 4);
        CHECK(stats.padded_groups == 0);
        CHECK(stats.root_reuses == (mode == CacheMode::FullPrefix ? 0 : 3));
        CHECK(stats.preparation.samples + stats.root_reuses == 4);
        CHECK(stats.write.samples == (mode == CacheMode::Branch ? 4 : 0));
        arena.release(root);
        CHECK_THROWS_AS(arena.snapshot(root,1),std::invalid_argument);
    }
}

TEST_CASE("the full fixed pool budget includes every group and exactly one projection per slot") {
    auto budget = plan_cache({},82,32,601,CacheMode::Branch,torch::kCPU,1LL<<30);
    CHECK(budget.self_kv == 19232LL*96*1024);
    CHECK(budget.z == 19232LL*8*1024);
    CHECK(budget.root_kv == 32LL*1968*1024);
    CHECK(budget.allocated() == budget.required);
    CHECK_THROWS_AS(plan_cache({},82,INT32_MAX,INT32_MAX,CacheMode::Branch,torch::kCPU,0),std::overflow_error);
}

TEST_CASE("mixed length branches and fresh segments match full prefixes on every CPU board") {
    c10::InferenceMode guard;
    torch::manual_seed(73);
    PolicyValueModel model(test_model::small());
    for (int n : kBoardSides) {
        CAPTURE(n);
        check_branches(model, BoardSize{n});
        check_segments(model, BoardSize{n});
    }
    check_mask(torch::kCPU);
}

TEST_CASE("mixed length slots and sibling appends match complete prefixes on CUDA") {
    c10::InferenceMode guard;
    torch::manual_seed(73);
    PolicyValueModel model(test_model::small());
    model.to(torch::kCUDA);
    check_branches(model, kBoard9);
    check_mask(torch::kCUDA);
}

TEST_CASE("fresh 12-6-2 segment ROOT and mixed-length siblings agree with full CUDA forwards") {
    c10::InferenceMode guard;
    torch::manual_seed(42);
    PolicyValueModel model;
    model.to(torch::kCUDA);
    check_segments(model, kBoard9);
}
}  // namespace
}  // namespace xiaqi
