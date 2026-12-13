#include "model/model_parts.h"
#include "model/test_config.h"
#include <catch2/catch_test_macros.hpp>
#include <torch/csrc/autograd/autograd.h>
#include <cmath>

namespace xiaqi {
namespace {

void same_output(const ModelOutput& a, const ModelOutput& b) {
    for (auto field : {&ModelOutput::hidden, &ModelOutput::logits, &ModelOutput::v, &ModelOutput::score_mean, &ModelOutput::score_stdev}) {
        CHECK(torch::allclose(a.*field, b.*field, 1e-4, 1e-5));
    }
}

TEST_CASE("one model decodes three board sizes and reuses a prepared root for different prefixes") {
    torch::NoGradGuard guard;
    torch::manual_seed(57);
    MuZeroModel model(test_model::small());
    for (int n : {9,13,19}) {
        CAPTURE(n);
        const int pass = n*n;
        auto obs = torch::randn({2,18,n,n});
        auto memory = model.encode(obs);
        REQUIRE(memory.sizes().vec() == std::vector<int64_t>{2,pass+1,32});
        auto root = model.prepare_root(memory);
        CHECK(root.board_size() == n);
        auto ids = torch::tensor({{0,pass-1,pass,pass}, {pass-1,pass-1,-1,999}}, torch::kInt64);
        auto lengths = torch::tensor({4,2}, torch::kInt64);
        auto branch = model.decode(root,ids,lengths);
        REQUIRE(branch.logits.sizes().vec() == std::vector<int64_t>{2,5,pass+1});
        auto scores = model.score_logits(branch.hidden,n);
        REQUIRE(scores.sizes().vec() == std::vector<int64_t>{2,5,2*pass+1});
        CHECK(torch::allclose(scores.softmax(-1).sum(-1), torch::ones({2,5})));
        CHECK((branch.score_stdev > 0).all().item<bool>());
        CHECK_THROWS_AS(model.score_logits(branch.hidden,0),std::invalid_argument);
        same_output(branch,model.forward(obs,ids,lengths));
        auto sibling = ids.clone();
        sibling[0][0] = pass;
        same_output(model.decode(root,sibling,lengths),model.decode(memory,sibling,lengths));
        same_output(branch,model.decode(root,ids,lengths));
        auto empty = ids.narrow(1,0,0);
        same_output(model.decode(root,empty,torch::zeros_like(lengths)),
                    model.forward(obs,empty,torch::zeros_like(lengths)));
    }
    auto memory = torch::zeros({1,82,32});
    for (int tokens : {1,80,101}) {
        CHECK_THROWS_AS(model.prepare_root(torch::zeros({1,tokens,32})), std::invalid_argument);
    }
    CHECK_THROWS_AS(model.prepare_root(memory.to(torch::kFloat64)), std::invalid_argument);
    auto root = model.prepare_root(memory);
    MuZeroModel other(test_model::small());
    CHECK_THROWS_AS(other.decode(root, torch::empty({1,0},torch::kInt64), torch::zeros({1},torch::kInt64)),
                    std::invalid_argument);
}

TEST_CASE("policy gain folded into cached keys matches post-dot gain and gradients at every action") {
    torch::manual_seed(17);
    auto c = test_model::small();
    MuZeroModel model(c);
    auto p = model.named_parameters();
    auto gain = p["policy.gain_raw"];
    REQUIRE(gain.dim() == 0);
    REQUIRE(torch::softplus(gain).item<float>() == 1.f);
    {
        torch::NoGradGuard guard;
        gain.fill_(std::log(std::expm1(2.5)));
    }
    auto memory = torch::randn({2,362,c.width}).requires_grad_(true);
    auto actions = torch::tensor({{0,360,361},{361,17,-99}},torch::kInt64);
    auto root = model.prepare_root(memory);
    auto out = model.decode(root,actions,torch::tensor({3,2},torch::kInt64));

    // 独立参考先逐头点积，再重排 CLS，最后施加增益。直接给出两行的空间索引。
    auto slots = torch::tensor({{0,1,361,0},{0,0,18,0}},torch::kInt64);
    auto board = board_angles(19, 2, c.board_rope_base, torch::kCPU);
    auto normalized = [&](const torch::Tensor& x, const torch::Tensor& weight) {
        auto v = x.matmul(weight.t()).unflatten(-1,{c.heads,-1}).transpose(1,2);
        return v / (v.square().mean(-1,true) + 1e-6).sqrt();
    };
    auto q = rotate_pairs(normalized(out.hidden,p["policy.q.weight"]),select_angles(board,slots));
    auto k = rotate_pairs(normalized(memory,p["policy.k.weight"]),board);
    auto dots = q.matmul(k.transpose(-1,-2)).sum(1);
    auto expected = torch::cat({dots.narrow(-1,1,361),dots.narrow(-1,0,1)},-1)
                    * (torch::softplus(gain) / std::sqrt(c.width));
    CHECK(torch::allclose(out.logits,expected,1e-4,1e-5));
    auto loss = [](const torch::Tensor& logits) { return -logits.log_softmax(-1).select(-1,361).mean(); };
    torch::autograd::variable_list inputs{gain,p["policy.q.weight"],p["policy.k.weight"],memory,out.hidden};
    auto actual_grad = torch::autograd::grad({loss(out.logits)},inputs,{},true);
    auto reference_grad = torch::autograd::grad({loss(expected)},inputs);
    for (size_t i = 0; i < inputs.size(); ++i) {
        CAPTURE(i);
        CHECK(actual_grad[i].norm().item<float>() > 0);
        CHECK(torch::allclose(actual_grad[i],reference_grad[i],1e-4,1e-5));
    }
}

TEST_CASE("full prefix translation compares aligned interior logits on a shifted 19x19 position") {
    torch::NoGradGuard guard;
    torch::manual_seed(23);
    MuZeroModel model(test_model::small());
    model.eval();
    const int n = 19, margin = 3; // stem 的三个 3×3 卷积在此区域都看不到零填充。
    auto obs = torch::zeros({2,18,n,n});
    obs.select(1,16).fill_(1);
    auto actions = torch::empty({2,2}, torch::kInt64);
    for (int shift : {0,1}) {
        obs[shift][0][7][8+shift] = 1;
        obs[shift][1][8][8+shift] = 1;
        obs[shift][2][7][8+shift] = 1;
        actions[shift][0] = 7*n + 9 + shift;
        actions[shift][1] = 8*n + 9 + shift;
    }
    auto aligned_error = [&] {
        auto out = model.forward(obs,actions,torch::full({2},2,torch::kInt64));
        auto points = out.logits.narrow(-1,0,n*n).unflatten(-1,{n,n}).narrow(2,margin,n-2*margin);
        const int overlap = n-2*margin-1;
        return points[0].narrow(-1,margin,overlap) - points[1].narrow(-1,margin+1,overlap);
    };
    auto rms_by_depth = aligned_error().square().mean({1,2}).sqrt();
    CAPTURE(rms_by_depth);
    CHECK(rms_by_depth.isfinite().all().item<bool>());

    // 关闭 Transformer 残差分支，隔离共享 stem、动作投影及普通点对的策略读出。
    for (auto& p : model.named_parameters()) {
        if (p.key().ends_with("_scale")) p.value().zero_();
    }
    auto ordinary = aligned_error().narrow(0,1,2);
    CHECK(ordinary.abs().max().item<float>() < 1e-5f);
}

}  // namespace
}  // namespace xiaqi
