#include "model/model_parts.h"
#include "model/test_config.h"
#include "training_window/training_window.h"
#include "training_window/test_games.h"
#include <catch2/catch_test_macros.hpp>

namespace xiaqi {
namespace {

TEST_CASE("action projection reads transformed points and CLS and skips right padding") {
    ActionInput input(4);
    auto p = input.named_parameters();
    {
        torch::NoGradGuard guard;
        p["root"].fill_(-3);
        p["projection.weight"].copy_(torch::eye(4).flip({0}) * 2);
    }
    auto game = replay_game(test_games::eight_views());
    std::vector<torch::Tensor> actions;
    for (auto symmetry : kBoardSymmetries) {
        auto w = make_training_window(game, 8, 6, {.symmetry = symmetry});
        auto& g = action_permutation(symmetry);
        REQUIRE(w.policy_target[0][g[0]].item<float>() == .75f);
        REQUIRE(w.policy_target[1][g[2]].item<float>() == 1.f);
        actions.push_back(w.actions);
    }
    auto ids = torch::stack(actions);
    auto memory = torch::arange(8*82*4, torch::kFloat32).reshape({8,82,4}).requires_grad_(true);
    ids.select(1, 5).fill_(-999); // 右填充内容不参与动作校验和取址。
    auto [fused, slots] = input.forward(memory, ids, torch::full({8}, 4, torch::kInt64));
    auto touched = torch::zeros({8,82}, torch::kBool);
    for (int b = 0; b < 8; ++b) {
        auto& g = action_permutation(kBoardSymmetries[b]);
        CHECK(torch::equal(fused[b][0], p["root"]));
        for (int i = 0; i < 2; ++i) {
            int a = g[i == 0 ? 0 : 2];
            auto expected = 2 * memory[b][1+a].flip({0});
            CHECK(torch::equal(fused[b][1+i], expected));
            CHECK(slots[b][1+i].item<int>() == 1+a);
            touched[b][1+a] = true;
        }
        auto pass = 2 * memory[b][0].flip({0});
        CHECK(torch::equal(fused[b].narrow(0,3,2), pass.expand({2,4})));
        touched[b][0] = true;
        CHECK(slots[b][0].item<int>() == 0);
        CHECK(slots[b].narrow(0,3,4).count_nonzero().item<int>() == 0);
        CHECK(fused[b].narrow(0,5,2).count_nonzero().item<int>() == 0);
    }
    fused.sum().backward();
    CHECK(torch::equal(memory.grad().abs().sum(-1).gt(0), touched));
    CHECK(p["projection.weight"].grad().abs().sum().item<float>() > 0);
    CHECK(touched[0][1].item<bool>());
    CHECK(touched.select(1,81).any().item<bool>());
}

TEST_CASE("attention uses independent query and key positions and unrotated values") {
    torch::NoGradGuard guard;
    Attention attention(8, 1);
    for (auto& p : attention.named_parameters()) p.value().copy_(torch::eye(8));
    auto memory = torch::zeros({1,82,8});
    memory[0][0][0] = 4;
    memory[0][81][1] = -2;
    auto q = torch::tensor({1.f, -3.f, 2.f, 0.f, 0.f, 0.f, 0.f, 1.f}).view({1,1,8});
    auto norm = [](const torch::Tensor& x) { return x / (x.square().mean(-1,true) + 1e-6).sqrt(); };
    auto board = board_angles(9, 2, 100., torch::kCPU);
    auto query_angles = select_angles(board, torch::tensor({{12}}, torch::kInt64));
    auto rq = rotate_pairs(norm(q).unsqueeze(1), query_angles).squeeze(1);
    auto rk = rotate_pairs(norm(memory), board);
    auto weights = (rq.matmul(rk.transpose(1,2)) / std::sqrt(8.)).softmax(-1);
    auto expected = weights.matmul(memory);
    auto read = attention.forward(q, memory, query_angles, board, false);
    CHECK(torch::allclose(read, expected, 1e-4, 1e-5));
    CHECK(read[0][0][0].item<float>() > 0);
    CHECK(read[0][0][1].item<float>() < 0);
    // 显式计算旋转 Q/K 后的完整注意力，V 仍取原内容。
    auto prefix_angles = prefix_angles_3d(9, torch::tensor({{0,81,1}},torch::kInt64), 8, 100., 256.);
    for (bool causal : {false,true}) {
        const int length = causal ? 3 : 82;
        auto sequence = torch::arange(length*8,torch::kFloat32).reshape({1,length,8}).sin();
        const auto& rotation = causal ? prefix_angles : board;
        auto rotated = rotate_pairs(norm(sequence).unsqueeze(1), rotation).squeeze(1);
        auto scores = rotated.matmul(rotated.transpose(1,2)) / std::sqrt(8.);
        if (causal) {
            auto future = torch::ones({length,length},torch::kBool).triu(1);
            scores.masked_fill_(future,-std::numeric_limits<float>::infinity());
        }
        auto reference = scores.softmax(-1).matmul(sequence);
        CHECK(torch::allclose(attention.forward(sequence,sequence,rotation,rotation,causal), reference, 1e-4, 1e-5));
    }
    // 均匀权重时，因果位置 i 的输出应为前 i+1 个 V 的均值（包含当前位置）。
    auto parameters = attention.named_parameters();
    parameters["q.weight"].zero_();
    parameters["k.weight"].zero_();
    auto prefix = torch::arange(3*8,torch::kFloat32).reshape({1,3,8});
    auto causal = attention.forward(prefix,prefix,prefix_angles,prefix_angles,true);
    auto visible = torch::tensor({1.f,2.f,3.f}).view({1,3,1});
    CHECK(torch::allclose(causal,prefix.cumsum(1)/visible));
}

TEST_CASE("each depth shares the three heads and any suffix leaves the earlier prefix causal") {
    torch::manual_seed(42);
    MuZeroModel model(test_model::small());
    auto obs = torch::randn({2,18,9,9});
    auto memory = model.encode(obs);
    auto actions = torch::tensor({{0,81,80},{81,0,0}}, torch::kInt64);
    auto lengths = torch::tensor({3,1}, torch::kInt64);
    auto out = model.decode(memory, actions, lengths);
    auto root = model.forward(obs, actions.narrow(1,0,0), torch::zeros_like(lengths));
    auto altered = actions.clone();
    altered[0][2] = 1;
    auto other = model.decode(memory, altered, lengths);
    for (auto field : {&ModelOutput::hidden, &ModelOutput::logits, &ModelOutput::v, &ModelOutput::score_mean, &ModelOutput::score_stdev}) {
        CHECK(torch::allclose(root.*field, (out.*field).narrow(1,0,1), 1e-4, 1e-5));
        CHECK(torch::allclose((out.*field).narrow(1,0,3), (other.*field).narrow(1,0,3), 1e-4, 1e-5));
    }
    auto p = model.named_parameters();
    auto head = [&](std::string name) {
        return torch::silu(out.hidden.matmul(p[name+".first.weight"].t())).matmul(p[name+".second.weight"].t());
    };
    REQUIRE(out.logits.sizes().vec() == std::vector<int64_t>{2,4,82});
    CHECK(torch::allclose(out.v, head("value").squeeze(-1).tanh()));
    CHECK(torch::allclose(out.score_mean, 18*head("score").select(-1,0)));
    CHECK(torch::allclose(out.score_stdev, 18*torch::softplus(head("score").select(-1,1))));
    out.v.sum().backward();
    CHECK(p["encoder.stem.input.weight"].grad().norm().item<float>() > 0);
    CHECK(p["decoder.input.projection.weight"].grad().norm().item<float>() > 0);
    model.zero_grad(true);
    root.v.sum().backward();
    CHECK(p["encoder.stem.input.weight"].grad().norm().item<float>() > 0);
    CHECK_FALSE(p["decoder.input.projection.weight"].grad().defined());
    CHECK_THROWS_AS(model.decode(memory, actions, lengths + 5), std::invalid_argument);
    CHECK_THROWS_AS(model.decode(memory, actions + 100, lengths), std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
