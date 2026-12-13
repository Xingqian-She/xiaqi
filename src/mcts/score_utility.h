#pragma once

namespace xiaqi {

inline constexpr double kDefaultScoreFactor = .20;

/// 根预测和中心均为根执子方净目数。side 为正棋盘边长，非法或非有限输入抛 invalid_argument。
double score_center(double root_mean, int side);

/// 同一执子方视角下，按 N(mean,stdev²) 估计相对 center 的反正切效用期望 [-1,1]。
/// 计分终局传 stdev=0，精确计算。非有限输入、负标准差或非正边长抛 invalid_argument。
double expected_score_utility(double mean, double stdev, double center, int side);

}  // namespace xiaqi
