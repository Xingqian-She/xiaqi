#pragma once

#include "go_env/go_env.h"
#include <array>
#include <optional>
#include <random>

namespace xiaqi {

struct ResignOptions {
    bool enabled = false;
    double threshold = -.95;
    int turns = 3;
    double disable_probability = .1;
    /// 阈值须在 [-1,1]，回合数为正，概率在 [0,1]，否则抛 invalid_argument。
    void validate() const;
};

/// 单盘单阈值，黑白独立；实际认输和试算共用。每个真实根在实走前按顺序调用一次。
class ResignStreak {
public:
    /// value 为当前方搜索均值 [-1,1]，越界抛 invalid_argument。严格低于阈值才累计。
    bool observe(Player player, double value, double threshold, int turns);
private:
    std::array<int,2> counts_{};
};

class Resignation {
public:
    /// 未指定 eligible 时仅在开启认输时抽一次豁免。指定时按整轮预抽名单决定，
    /// 不推进 game_rng。关闭总是优先。无效选项抛 invalid_argument。
    Resignation(ResignOptions options, std::mt19937_64& game_rng, std::optional<bool> eligible = {});
    /// 每个搜满的真实根调用一次，值域同 ResignStreak。关闭或豁免时始终返回 false。
    bool observe(Player player, double search_value);
    bool exempt() const { return options_.enabled && !active_; }
private:
    ResignOptions options_;
    bool active_;
    ResignStreak streak_;
};

inline constexpr std::array kTrialThresholds{-.90, -.95, -.98, -.99};
struct TrialHit {
    int turn = 0;  ///< 1 起算的首次触发手数，0 表示没有触发。
    Player player{};
};

/// 一盘的模拟认输，不使用随机数。顺序与 kTrialThresholds 一致。
struct ResignTrials {
    std::array<TrialHit, kTrialThresholds.size()> hits{};
    /// 输入真实根执子方、其搜索均值、即将实走的手数和连续回合要求。只保留每档首次触发。
    void observe(Player player, double value, int turn, int turns);
private:
    std::array<ResignStreak, kTrialThresholds.size()> streaks_;
};

struct TrialCounts {
    int wins = 0, draws = 0, losses = 0;  ///< 触发方最终胜、和、负。
    int64_t turn_sum = 0, saved_moves = 0;
};

struct TrialGroup {
    int games = 0;
    std::array<TrialCounts, kTrialThresholds.size()> counts{};
    /// 每盘结束后调用一次。排除实际认输盘，节省手数含原本即将实走的一手。
    void add(const ResignTrials& trials, GameResult result, int moves);
};

struct TrialReport {
    TrialGroup natural, exempt;  ///< 全部自然完局及其中随机豁免的子集。
};

}  // namespace xiaqi
