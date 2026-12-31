#include "model/model_parts.h"
#include "model/test_config.h"
#include "training_window/training_window.h"
#include "training_window/test_games.h"
#include <catch2/catch_test_macros.hpp>

namespace xiaqi {
namespace {

TEST_CASE("action projection reads transformed points and CLS and skips right padding") {
    ActionInput input(4,2);
    auto p = input.named_parameters();
    {
        torch::NoGradGuard guard;
        p["root"].fill_(-3);
        p["identities"][0].zero_();
        p["identities"][1].fill_(1);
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
    auto prefix = checked_prefix(memory,ids,torch::full({8},4,torch::kInt64));
    const auto& slots = prefix.slots;
    auto groups = input.forward(memory,prefix);
    auto fused = groups.select(2,0);
    CHECK(torch::equal(groups.narrow(1,0,5).select(2,1),fused.narrow(1,0,5)+1));
    CHECK(groups.narrow(1,5,2).count_nonzero().item<int>() == 0);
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
    auto read = attention.forward(q, memory, query_angles, board);
    CHECK(torch::allclose(read, expected, 1e-4, 1e-5));
    CHECK(read[0][0][0].item<float>() > 0);
    CHECK(read[0][0][1].item<float>() < 0);
    // 显式计算旋转 Q/K 后的完整注意力，V 仍取原内容。
    auto c = test_model::small();
    c.latent_tokens = 1;
    auto prefix_angles = PositionTable(c,9,2,torch::kCPU).latent_angles(torch::tensor({{0,81,1}},torch::kInt64));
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
        std::optional<torch::Tensor> mask;
        if (causal) mask = torch::ones({length,length},torch::kBool).tril();
        CHECK(torch::allclose(attention.forward(sequence,sequence,rotation,rotation,mask), reference, 1e-4, 1e-5));
    }
}

TEST_CASE("both masks expose whole groups, ignore padding and retain the last visible key") {
    torch::NoGradGuard guard;
    Attention attention(8,1);
    auto p = attention.named_parameters();
    for (auto key : {"q.weight","k.weight"}) p[key].zero_();
    for (auto key : {"v.weight","out.weight"}) p[key].copy_(torch::eye(8));
    PositionTable table(test_model::small(),9,2,torch::kCPU);
    Prefix prefix{torch::tensor({{0,1,2},{0,81,0}},torch::kInt64),torch::tensor({2,1},torch::kInt64)};
    auto keys = table.latent_angles(prefix.slots);
    auto values = torch::arange(1,12,2,torch::kFloat32).view({1,6,1}).expand({2,6,8}).clone();
    auto read = [&](int r, bool last) {
        auto q = torch::zeros({2,last?r:3*r,8});
        auto queries = r==2 ? keys : table.board_queries(3);
        if (last) queries = r==2 ? select_angles(table.board,torch::zeros({2,1},torch::kInt64))
                                 : table.leaf_queries(prefix.depths);
        auto mask = last ? leaf_mask(prefix,2) : group_mask(prefix,r,2);
        return attention.forward(q,values,queries,keys,mask).view({2,-1,r,8});
    };
    for (int r : {2,82}) {
        auto expected = torch::tensor({{2.f,4.f,6.f},{2.f,4.f,4.f}}).view({2,3,1,1});
        CHECK(torch::allclose(read(r,false),expected));
        CHECK(torch::allclose(read(r,true),torch::tensor({6.f,4.f}).view({2,1,1,1})));
        values.narrow(1,4,2).add_(6000);
        CHECK(torch::allclose(read(r,false).narrow(1,0,2),expected.narrow(1,0,2)));
        CHECK(torch::allclose(read(r,true),torch::tensor({2006.f,4.f}).view({2,1,1,1})));
        values[1][3].add_(8);
        CHECK(torch::allclose(read(r,true)[1],torch::full({1,r,8},6.f)));
        values[1][3].sub_(8);
        values.narrow(1,4,2).sub_(6000);
    }
}

TEST_CASE("each appended latent group matches complete dynamics before the board readout") {
    torch::NoGradGuard guard;
    torch::manual_seed(42);
    const auto c = test_model::small();
    Dynamics dynamics(c);
    auto memory = torch::randn({2,82,c.width});
    auto actions = torch::tensor({{0,81,80},{81,40,0}},torch::kInt64);
    PositionTable positions(c,9,3,torch::kCPU);
    auto prefix = checked_prefix(memory,actions,torch::full({2},3,torch::kInt64));
    auto latent = positions.latent_angles(prefix.slots);
    auto z = dynamics.forward(memory,prefix,positions,latent);
    REQUIRE(z.sizes().vec() == std::vector<int64_t>{2,4,2,32});
    auto cross = dynamics.root_kv(memory,positions.board);
    CHECK(torch::allclose(z,dynamics.forward(memory,prefix,positions,latent,cross),1e-4,1e-5));
    auto rows = torch::arange(2,actions.options());
    auto cache = torch::zeros({2,4,c.dynamics_layers,2,c.heads,c.latent_tokens,c.width/c.heads});
    for (int t=0; t<4; ++t) {
        CAPTURE(t);
        Prefix step{prefix.slots.narrow(1,0,t+1),torch::full_like(rows,t)};
        auto angles = positions.latent_angles(step.slots);
        auto state = dynamics.append(memory,step,positions,angles,cross,cache.narrow(1,0,t+1),
                                     rows,leaf_mask(step,c.latent_tokens));
        CHECK(torch::allclose(state,z.select(1,t),1e-4,1e-5));
        CHECK(torch::allclose(dynamics.forward(memory,step,positions,angles),z.narrow(1,0,t+1),1e-4,1e-5));
    }
    // 同批重算第一行的第 1 手和第二行的第 3 手。第一行尾部两组的 K/V 都不可见。
    auto mixed = checked_prefix(memory,actions,torch::tensor({1,3},torch::kInt64));
    cache[0].narrow(0,2,2).fill_(10000);
    auto state = dynamics.append(memory,mixed,positions,positions.latent_angles(mixed.slots),cross,cache,
                                 rows,leaf_mask(mixed,c.latent_tokens));
    CHECK(torch::allclose(state[0],z[0][1],1e-4,1e-5));
    CHECK(torch::allclose(state[1],z[1][3],1e-4,1e-5));
}

TEST_CASE("value head applies the same scalar readout to each prefix") {
    ValueHead head(8,5);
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
    CHECK(p["representation.stem.input.weight"].grad().norm().item<float>() > 0);
    CHECK(p["dynamics.input.projection.weight"].grad().norm().item<float>() > 0);
    model.zero_grad(true);
    root.v.sum().backward();
    CHECK(p["representation.stem.input.weight"].grad().norm().item<float>() > 0);
    CHECK_FALSE(p["dynamics.input.projection.weight"].grad().defined());
    CHECK_THROWS_AS(model.decode(memory, actions, lengths + 5), std::invalid_argument);
    CHECK_THROWS_AS(model.decode(memory, actions + 100, lengths), std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
