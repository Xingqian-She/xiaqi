#include "model/model_parts.h"
#include "model/test_config.h"
#include "go_env/go_action.h"
#include "go_observation/root_observation.h"
#include <catch2/catch_test_macros.hpp>
#include <array>
#include <numeric>

namespace xiaqi {
namespace {

TEST_CASE("stem normalizes channels independently and root memory follows board action order") {
    torch::NoGradGuard guard;
    auto c = test_model::small();
    c.layer_scale = 0;  // Encoder 的残差分支关闭，直接读到 stem 的输出。
    PolicyValueModel model(c);
    auto p = model.named_parameters();
    auto conv = p["encoder.stem.input.weight"];
    conv.zero_();
    for (int i = 0; i < c.width; ++i) conv[i][0][1][1] = i + 1;
    auto residual = p["encoder.stem.conv_0.weight"];
    residual.zero_();
    for (int i = 0; i < c.width; ++i) residual[i][i][1][1] = 1;
    p["encoder.stem.conv_1.weight"].zero_();
    auto obs = torch::zeros({2,kObservationChannels,9,9});
    obs[0][0][0][0] = 2;
    obs[1][0][6][3] = -3;
    auto board = obs.select(1,0).unsqueeze(-1) * torch::arange(1, c.width + 1);
    auto centered = board - board.mean(-1,true);
    auto expected = board + torch::silu(centered / (centered.square().mean(-1,true) + 1e-5).sqrt());
    auto h = model.encode(obs);
    REQUIRE(h.sizes().vec() == std::vector<int64_t>{2,82,c.width});
    CHECK(torch::allclose(h.narrow(1,1,81), expected.flatten(1,2), 1e-4, 1e-5));
    CHECK(torch::equal(h.select(1,0), p["encoder.cls"].expand({2,-1})));
    CHECK_THROWS_AS(model.encode(obs.to(torch::kFloat64)), std::invalid_argument);
    CHECK_THROWS_AS(model.encode(obs.select(0,0)), std::invalid_argument);
    CHECK_THROWS_AS(model.encode(torch::zeros({1,18,8,8})), std::invalid_argument);
    CHECK_THROWS_AS(model.encode(torch::zeros({1,18,9,13})), std::invalid_argument);
    c.heads = 3;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.heads = 8; // 4 维头只有两个旋转平面。
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
}

TEST_CASE("axial RoPE rotates every CLS plane by pi and places tengen at the origin") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        auto angles = board_angles(n, 2, 100., torch::kCPU);
        auto pairs = torch::arange(1,9,torch::kFloat32).expand({2,3,1+n*n,8});
        auto rotated = rotate_pairs(pairs, angles);
        CHECK(torch::equal(rotated.select(2,0), -pairs.select(2,0)));
        const int center = 1 + n*n/2;
        CHECK(torch::equal(rotated.select(2,center), pairs.select(2,center)));
        // 从天元向右 3 列，向下 2 行，相位与棋盘边长无关。
        const int location = center + 3 - 2*n;
        auto phase = torch::tensor({3.f, .3f, -2.f, -.2f});
        CHECK(torch::allclose(angles.cosine[location], phase.cos()));
        CHECK(torch::allclose(angles.sine[location], phase.sin()));
    }
    for (int n : {-1, 0, 10, 12, 14, 16, 18}) {
        CHECK_THROWS_AS(board_angles(n, 2, 100., torch::kCPU), std::invalid_argument);
    }
}

TEST_CASE("first training configuration has exactly the six registered parameter subtotals") {
    PolicyValueModel model;
    std::array<int64_t,6> totals{};
    for (const auto& p : model.named_parameters()) {
        const auto& name = p.key();
        REQUIRE(p.value().requires_grad());
        REQUIRE_FALSE(name.ends_with(".bias"));
        if (name.starts_with("encoder.stem.")) totals[0] += p.value().numel();
        else if (name.starts_with("encoder.layer_")) totals[1] += p.value().numel();
        else if (name.starts_with("decoder.layer_")) totals[2] += p.value().numel();
        else if (name == "encoder.cls" || name == "decoder.input.root") totals[3] += p.value().numel();
        else if (name == "decoder.input.projection.weight") totals[4] += p.value().numel();
        else {
            REQUIRE((name.starts_with("policy.") || name.starts_with("value.")));
            totals[5] += p.value().numel();
        }
    }
    CHECK(totals == std::array<int64_t,6>{10742784,231309312,38356992,1536,589824,1770241});
    CHECK(std::accumulate(totals.begin(), totals.end(), int64_t{0}) == 282770689);
}

}  // namespace
}  // namespace xiaqi
