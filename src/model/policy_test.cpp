#include "model/model_parts.h"
#include "model/test_config.h"
#include "go_env/go_action.h"
#include <catch2/catch_test_macros.hpp>
#include <torch/csrc/autograd/autograd.h>
#include <cmath>

namespace xiaqi {
namespace {

void same_output(const ModelOutput& a, const ModelOutput& b) {
    for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
        CHECK(torch::allclose(a.*field, b.*field, 1e-4, 1e-5));
    }
}

TEST_CASE("six board sizes read each truncated prefix, padding and sibling rows independently") {
    torch::NoGradGuard guard;
    torch::manual_seed(57);
    const auto c = test_model::small();
    PolicyValueModel model(c);
    auto dynamics = model.named_children()["dynamics"]->as<Dynamics>();
    for (int n : kBoardSides) {
        CAPTURE(n);
        const int pass = n*n;
        auto obs = torch::randn({2,18,n,n});
        auto memory = model.encode(obs);
        REQUIRE(memory.sizes().vec() == std::vector<int64_t>{2,pass+1,32});
        auto ids = torch::tensor({{0,81,pass-1,0,pass},{pass-1,pass,-1,999,-3}}, torch::kInt64);
        auto lengths = torch::tensor({5,2}, torch::kInt64);
        auto branch = model.decode(memory,ids,lengths);
        REQUIRE(branch.logits.sizes().vec() == std::vector<int64_t>{2,6,pass+1});
        REQUIRE(branch.v.sizes().vec() == std::vector<int64_t>{2,6});
        same_output(branch, model.forward(obs,ids,lengths));
        auto leaf = model.predict_leaf(memory,ids,lengths);
        PositionTable table(c,n,5,torch::kCPU);
        auto latents = [&](const torch::Tensor& h, const torch::Tensor& actions, const torch::Tensor& depths) {
            auto prefix = checked_prefix(h,actions,depths);
            return dynamics->forward(h,prefix,table,table.latent_angles(prefix.slots));
        };
        auto z = latents(memory,ids,lengths);
        for (int b : {0,1}) {
            int length = lengths[b].item<int>();
            for (int t=0; t<=length; ++t) {
                CAPTURE(b,t);
                auto h = memory.narrow(0,b,1);
                auto actions = ids.narrow(0,b,1).narrow(1,0,t);
                auto depth = torch::full({1},t,ids.options());
                auto expected = model.decode(h,actions,depth);
                CHECK(torch::allclose(z[b][t],latents(h,actions,depth)[0][t],1e-4,1e-5));
                for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
                    CHECK(torch::allclose((branch.*field)[b][t],(expected.*field)[0][t],1e-4,1e-5));
                    if (t==length) CHECK(torch::allclose((leaf.*field)[b][0],(expected.*field)[0][t],1e-4,1e-5));
                }
            }
        }
        auto sibling = ids.clone();
        sibling[0][0] = pass;
        sibling[1].narrow(0,2,3).fill_(0);
        auto other = model.decode(memory,sibling,lengths);
        for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
            CHECK(torch::allclose((branch.*field)[1],(other.*field)[1],1e-4,1e-5));
            CHECK_FALSE(torch::allclose((branch.*field)[0],(other.*field)[0]));
        }
    }
    auto empty = torch::empty({1,0},torch::kInt64), zero = torch::zeros({1},torch::kInt64);
    for (int tokens : {1,80,101})
        CHECK_THROWS_AS(model.decode(torch::zeros({1,tokens,32}),empty,zero),std::invalid_argument);
    CHECK_THROWS_AS(model.decode(torch::zeros({1,82,32},torch::kFloat64),empty,zero),std::invalid_argument);
}

TEST_CASE("prediction reads visible groups first then mixes all points on exactly one board") {
    torch::NoGradGuard guard;
    auto c = test_model::small();
    c.width = 8;
    c.heads = 1;
    c.prediction_layers = 1;
    c.layer_scale = 1;
    Prediction prediction(c);
    auto params = prediction.named_parameters();
    params["layer_0.ffn_scale"].zero_();
    for (std::string sub : {"layer_0.self.","layer_0.cross."}) {
        for (auto part : {"q.weight","k.weight"}) params[sub+part].zero_();
        for (auto part : {"v.weight","out.weight"}) params[sub+part].copy_(torch::eye(8));
    }
    PositionTable table(c,9,2,torch::kCPU);
    Prefix prefix{torch::tensor({{0,12,0}},torch::kInt64),torch::tensor({2},torch::kInt64)};
    auto h = torch::arange(82*8,torch::kFloat32).sin().view({1,82,8});
    auto z = torch::arange(6*8,torch::kFloat32).cos().view({1,3,2,8});
    auto read = [&] {
        return prediction.forward(h,z,table.board,table.board_queries(3),table.latent_angles(prefix.slots),
                                  group_mask(prefix,82,2));
    };
    auto boards = read();
    for (int i : {0,1,2}) {
        auto x = h[0] + z[0].narrow(0,0,i+1).flatten(0,1).mean(0);
        auto expected = x + (x / torch::sqrt(x.square().mean(-1,true)+1e-6)).mean(0);
        CHECK(torch::allclose(boards[0][i],expected,1e-4,1e-5));
    }
    z[0][2].add_(17);
    auto changed = read();
    CHECK(torch::equal(boards[0].narrow(0,0,2),changed[0].narrow(0,0,2)));
    CHECK_FALSE(torch::allclose(boards[0][2],changed[0][2]));
}

TEST_CASE("root memory receives both the direct board gradient and the indirect gradient through Z") {
    torch::manual_seed(617);
    const auto c = test_model::small();
    PolicyValueModel model(c);
    auto modules = model.named_children();
    auto h = model.encode(torch::randn({2,18,9,9})).detach().requires_grad_(true);
    auto actions = torch::tensor({{48,32,81,29,0},{81,11,-1,0,0}},torch::kInt64);
    auto lengths = torch::tensor({5,2},torch::kInt64);
    auto valid = torch::arange(6).unsqueeze(0) <= lengths.unsqueeze(1);
    auto loss = [&](const ModelOutput& out) {
        auto ce = -out.logits.log_softmax(-1).select(-1,3);
        return (ce + (out.v-.6).square()).masked_select(valid).mean();
    };
    auto expected = torch::autograd::grad({loss(model.decode(h,actions,lengths))},{h})[0];

    // 用独立的两份 H₀ 分别承接预测的直连和动力学的回传，逐手截断、只取末位。
    auto direct = h.detach().clone().requires_grad_(true);
    auto via_z = h.detach().clone().requires_grad_(true);
    PositionTable table(c,9,5,torch::kCPU);
    std::vector<torch::Tensor> boards;
    for (int i=0; i<=5; ++i) {
        auto p = checked_prefix(via_z,actions.narrow(1,0,i),lengths.clamp_max(i));
        auto angles = table.latent_angles(p.slots);
        auto z = modules["dynamics"]->as<Dynamics>()->forward(via_z,p,table,angles);
        boards.push_back(modules["prediction"]->as<Prediction>()->forward(
            direct,z,table.board,table.leaf_queries(p.depths),angles,leaf_mask(p,c.latent_tokens)));
    }
    auto board = torch::cat(boards,1);
    auto separate = loss({modules["policy"]->as<PolicyHead>()->forward(board),
                          modules["value"]->as<ValueHead>()->forward(board.select(2,0))});
    auto gradients = torch::autograd::grad({separate},{direct,via_z});
    for (auto& g : gradients) REQUIRE(g.norm().item<float>() > 1e-6);
    CHECK(torch::allclose(gradients[0]+gradients[1],expected,1e-4,1e-6));
}

TEST_CASE("point pass and value use distinct linear weights on one shared predicted board") {
    PolicyHead policy(2);
    ValueHead value(2,1);
    {
        torch::NoGradGuard guard;
        auto p = policy.named_parameters();
        p["point.weight"].copy_(torch::tensor({{2.f,-1.f}}));
        p["pass.weight"].copy_(torch::tensor({{-1.f,3.f}}));
        auto v = value.named_parameters();
        v["first.weight"].copy_(torch::tensor({{1.f,1.f}}));
        v["second.weight"].fill_(.5);
    }
    auto board = torch::tensor({{{{1.f,2.f},{3.f,4.f},{-2.f,1.f}}}}).requires_grad_(true);
    auto logits = policy.forward(board);
    CHECK(torch::equal(logits,torch::tensor({{{2.f,-5.f,5.f}}})));
    auto v = value.forward(board.select(2,0));
    CHECK(std::abs(v.item<float>()-std::tanh(1.5/(1+std::exp(-3.)))) < 1e-6);
    logits.sum().backward();
    CHECK(torch::equal(board.grad(),torch::tensor({{{{-1.f,3.f},{2.f,-1.f},{2.f,-1.f}}}})));
}

TEST_CASE("full prefix translation compares aligned interior logits on a shifted 19x19 position") {
    torch::NoGradGuard guard;
    torch::manual_seed(23);
    PolicyValueModel model(test_model::small());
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

    // 关闭 Transformer 残差分支，隔离共享 stem 和逐点策略读出。
    for (auto& p : model.named_parameters()) {
        if (p.key().ends_with("_scale")) p.value().zero_();
    }
    auto ordinary = aligned_error().narrow(0,1,2);
    CHECK(ordinary.abs().max().item<float>() < 1e-5f);
}

}  // namespace
}  // namespace xiaqi
