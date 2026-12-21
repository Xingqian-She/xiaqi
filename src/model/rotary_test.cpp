#include "model/rotary.h"
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace xiaqi {
namespace {

TEST_CASE("rotary channel pairs turn by opposite signed quarter turns") {
    // (x,y) 分别转 +90°、-90°，再用同一相位核对第二行的广播。
    const RotaryAngles angles{torch::zeros({2}), torch::tensor({1.f, -1.f})};
    auto x = torch::tensor({{2.f,3.f,5.f,7.f},{-1.f,2.f,-3.f,-4.f}});
    auto expected = torch::tensor({{-3.f,2.f,7.f,-5.f},{-2.f,-1.f,-4.f,3.f}});
    CHECK(torch::equal(rotate_pairs(x,angles),expected));
}

TEST_CASE("3D axial RoPE resolves opposite corners repeated actions and depth 32 in each row") {
    const int64_t n = 19;
    // [ROOT, 左下角或右上角, 同一落点, pass, ..., 同一落点]。
    auto slots = torch::zeros({2,33}, torch::kInt64);
    for (int t : {1,2,32}) {
        slots[0][t] = 1;
        slots[1][t] = n*n;
    }
    for (int d : {8,64}) {
        auto angles = prefix_angles_3d(n, slots, d, 100., 256.);
        REQUIRE(angles.cosine.sizes().vec() == std::vector<int64_t>{2,1,33,d/2});
        const int xy = d == 8 ? 1 : 12;
        const int depth = d == 8 ? 2 : 8;
        for (int row : {0,1}) {
            for (int t : {0,1,2,3,32}) {
                std::vector<float> cosines, sines;
                for (int axis = 0; axis < 2; ++axis) {
                    for (int j = 0; j < xy; ++j) {
                        double frequency = d == 8 ? .1 : std::pow(10., -j / 6.);
                        double phase = (row == 0 ? -9. : 9.) * frequency;
                        bool special = t == 0 || t == 3;
                        cosines.push_back(special ? -1. : std::cos(phase));
                        sines.push_back(special ? 0. : std::sin(phase));
                    }
                }
                for (int j = 0; j < depth; ++j) {
                    double phase = t * std::exp2(d == 8 ? -4*j : -j);
                    cosines.push_back(std::cos(phase));
                    sines.push_back(std::sin(phase));
                }
                CAPTURE(d,row,t);
                CHECK(torch::allclose(angles.cosine[row][0][t], torch::tensor(cosines), 1e-5, 2e-6));
                CHECK(torch::allclose(angles.sine[row][0][t], torch::tensor(sines), 1e-5, 2e-6));
            }
        }
    }
}

TEST_CASE("first training RoPE 24 and 14 uses independent spatial and depth spectra") {
    auto indices = torch::tensor({{0,81,81}},torch::kInt64);
    auto a = prefix_angles_3d(9,indices,64,24.,14.);
    for (int j=0; j<32; ++j) {
        double phase = j < 24 ? 4 * std::pow(24.,-(j%12)/12.) : 2 * std::pow(14.,-(j-24)/8.);
        CHECK(std::abs(a.cosine[0][0][2][j].item<double>()-std::cos(phase)) < 2e-6);
        CHECK(std::abs(a.sine[0][0][2][j].item<double>()-std::sin(phase)) < 2e-6);
    }
}

TEST_CASE("ordinary spatial pairs depend only on displacement while ROOT has a fixed phase") {
    const int n = 13;
    // 两行的点对相差 (列 +2, 行 -1)，第 2 行是第 1 行的整体平移。
    auto slot = [n](int row, int col) { return 1 + n*row + col; };
    auto indices = torch::tensor({{0,slot(3,4),slot(2,6)}, {0,slot(7,5),slot(6,7)}}, torch::kInt64);
    auto q = torch::arange(64, torch::kFloat32).cos();
    auto k = torch::arange(64, torch::kFloat32).sin();
    auto board = board_angles(n, 16, 100., torch::kCPU);
    for (auto angles : {select_angles(board, indices), prefix_angles_3d(n, indices, 64, 100., 256.)}) {
        auto rq = rotate_pairs(q, angles).select(1,0);
        auto rk = rotate_pairs(k, angles).select(1,0);
        auto paired = (rq.select(1,1) * rk.select(1,2)).sum(-1);
        CHECK(torch::allclose(paired[0], paired[1], 1e-5, 1e-5));
        auto from_root = (rq.select(1,0) * rk.select(1,2)).sum(-1);
        CHECK(std::abs((from_root[1] - from_root[0]).item<float>()) > 1e-3);
    }
}

}  // namespace
}  // namespace xiaqi
