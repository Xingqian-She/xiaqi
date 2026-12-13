#include "mcts/score_utility.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace xiaqi {
namespace {
constexpr double scale = .5;
constexpr int steps = 120;
constexpr double dz = .05;

// 标准正态的对称格点。每次新叶评估一次，选边和重复回传只读结果。
const auto weights = [] {
    std::array<double,2*steps+1> w{};
    double sum = 0;
    for (int i = -steps; i <= steps; ++i) {
        double z = i*dz;
        sum += (w[i+steps] = std::exp(-.5*z*z));
    }
    for (double& v : w) v /= sum;
    return w;
}();
}

double score_center(double mean, int side) {
    if (side <= 0 || !std::isfinite(mean)) throw std::invalid_argument("invalid root score");
    return std::clamp(.75*mean,mean-scale*side,mean+scale*side);
}

double expected_score_utility(double mean, double stdev, double center, int side) {
    if (side <= 0 || !std::isfinite(mean) || !std::isfinite(center) || !std::isfinite(stdev) || stdev < 0)
        throw std::invalid_argument("invalid score estimate");
    if (mean == center) return 0;
    const double x = (mean-center)/(scale*side);
    constexpr double factor = 2/std::numbers::pi;
    if (stdev == 0) return factor*std::atan(x);
    const double delta = stdev/(scale*side)*dz;
    double total = weights[steps]*std::atan(x);
    for (int i = 1; i <= steps; ++i)
        total += weights[steps+i]*(std::atan(x+i*delta)+std::atan(x-i*delta));
    return factor*total;
}

}  // namespace xiaqi
