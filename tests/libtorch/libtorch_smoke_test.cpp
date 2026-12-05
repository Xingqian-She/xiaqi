#include <catch2/catch_test_macros.hpp>
#include <torch/cuda.h>
#include <torch/types.h>

namespace {

void check_sum_of_squares(torch::DeviceType device_type) {
    const auto options = torch::TensorOptions().device(device_type).dtype(torch::kFloat32);
    const auto input = torch::tensor({1.0f, 2.0f, 3.0f}, options.requires_grad(true));
    const auto loss = input.square().sum();
    REQUIRE(loss.device().type() == device_type);
    REQUIRE(loss.item<float>() == 14.0f);

    loss.backward();
    const auto gradient = input.grad();
    REQUIRE(gradient.defined());
    REQUIRE(gradient.device() == input.device());
    REQUIRE(torch::equal(gradient.cpu(), torch::tensor({2.0f, 4.0f, 6.0f})));
}

TEST_CASE("CPU forward and backward", "[cpu]") {
    check_sum_of_squares(torch::kCPU);
}

TEST_CASE("CUDA forward and backward", "[cuda]") {
    REQUIRE(torch::cuda::is_available());
    check_sum_of_squares(torch::kCUDA);
}

}  // namespace
