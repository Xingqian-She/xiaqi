#include "model/model_parts.h"
#include "model/search_inference.h"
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
        const auto g = game.board_size().action_permutation(symmetry);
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
        const auto g = game.board_size().action_permutation(kBoardSymmetries[b]);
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

TEST_CASE("incremental decoder states match the complete prefix before both readouts") {
    torch::NoGradGuard guard;
    torch::manual_seed(42);
    const auto config = test_model::small();
    const int d = config.width / config.heads;
    CausalDecoder decoder(config);
    auto memory = torch::randn({2, 82, config.width});
    auto board = board_angles(9, d / 4, config.board_rope_base, torch::kCPU);
    auto actions = torch::tensor({{0, 81, 80}, {81, 40, 0}}, torch::kInt64);
    auto full = decoder.forward(memory, 9, board, actions, torch::full({2}, 3, torch::kInt64));

    auto slots = torch::cat({torch::zeros({2, 1}, actions.options()), action_memory_indices(actions, 81)}, 1);
    auto phases = prefix_angles_3d(9, slots, d, config.board_rope_base, config.depth_rope_base);
    auto cross = decoder.root_kv(memory, board);
    auto rows = torch::arange(2, actions.options());
    const auto length = slots.size(1);
    auto cache = torch::zeros({2, length, config.decoder_layers, 2, config.heads, d});
    for (int64_t i = 0; i < length; ++i) {
        CAPTURE(i);
        auto depths = torch::full_like(rows, i);
        auto spatial = select_angles(board, slots.narrow(1, i, 1));
        RotaryAngles phase{phases.cosine.narrow(2, i, 1), phases.sine.narrow(2, i, 1)};
        auto state = decoder.incremental(memory, slots.select(1, i), i == 0, phase, spatial,
                                         cross, cache, rows, depths, visible_prefix_keys(depths, length));
        CHECK(torch::allclose(state, full.hidden.narrow(1, i, 1), 1e-4, 1e-5));
    }
}

TEST_CASE("value head applies the same scalar readout to each prefix") {
    ValueHead head(8);
    const auto p = head.named_parameters();
    auto hidden = torch::randn({2,4,8});
    auto features = torch::silu(hidden.matmul(p["first.weight"].t()));
    auto expected = features.matmul(p["second.weight"].t()).squeeze(-1).tanh();
    CHECK(torch::allclose(head.forward(hidden), expected));
}

TEST_CASE("each depth shares both heads and any suffix leaves the earlier prefix causal") {
    torch::manual_seed(42);
    PolicyValueModel model(test_model::small());
    auto obs = torch::randn({2,18,9,9});
    auto memory = model.encode(obs);
    auto actions = torch::tensor({{0,81,80},{81,0,0}}, torch::kInt64);
    auto lengths = torch::tensor({3,1}, torch::kInt64);
    auto out = model.decode(memory, actions, lengths);
    auto root = model.forward(obs, actions.narrow(1,0,0), torch::zeros_like(lengths));
    auto altered = actions.clone();
    altered[0][2] = 1;
    auto other = model.decode(memory, altered, lengths);
    for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
        CHECK(torch::allclose(root.*field, (out.*field).narrow(1,0,1), 1e-4, 1e-5));
        CHECK(torch::allclose((out.*field).narrow(1,0,3), (other.*field).narrow(1,0,3), 1e-4, 1e-5));
    }
    auto p = model.named_parameters();
    REQUIRE(out.logits.sizes().vec() == std::vector<int64_t>{2,4,82});
    REQUIRE(out.v.sizes().vec() == std::vector<int64_t>{2,4});
    CHECK((out.v.abs() <= 1).all().item<bool>());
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
