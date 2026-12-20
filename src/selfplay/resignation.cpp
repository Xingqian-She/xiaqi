#include "selfplay/resignation.h"
#include <stdexcept>

namespace xiaqi {

void ResignOptions::validate() const {
    if (!(threshold >= -1 && threshold <= 1)) throw std::invalid_argument("resign_threshold must be in [-1,1]");
    if (turns < 1) throw std::invalid_argument("resign_turns must be positive");
    if (!(disable_probability >= 0 && disable_probability <= 1))
        throw std::invalid_argument("resign_disable_probability must be in [0,1]");
}

Resignation::Resignation(ResignOptions options, std::mt19937_64& rng, std::optional<bool> eligible)
    : options_(options) {
    options.validate();
    active_ = options.enabled && (eligible ? *eligible : !std::bernoulli_distribution(options.disable_probability)(rng));
}

bool ResignStreak::observe(Player player, double value, double threshold, int turns) {
    if (!(value >= -1 && value <= 1)) throw std::invalid_argument("invalid root search value");
    int& count = counts_[player == Player::Black ? 0 : 1];
    count = value < threshold ? count+1 : 0;
    return count >= turns;
}

bool Resignation::observe(Player player, double value) {
    return streak_.observe(player, value, options_.threshold, options_.turns) && active_;
}

void ResignTrials::observe(Player player, double value, int turn, int turns) {
    for (size_t i = 0; i < hits.size(); ++i) {
        if (!hits[i].turn && streaks_[i].observe(player, value, kTrialThresholds[i], turns))
            hits[i] = {turn, player};
    }
}

void TrialGroup::add(const ResignTrials& trials, GameResult result, int moves) {
    if (result.reason == EndReason::Resignation) return;
    ++games;
    for (size_t i = 0; i < counts.size(); ++i) {
        auto hit = trials.hits[i];
        if (!hit.turn) continue;
        auto& total = counts[i];
        const int outcome = result.outcome_for(hit.player);
        if (outcome > 0) ++total.wins;
        else if (outcome < 0) ++total.losses;
        else ++total.draws;
        total.turn_sum += hit.turn;
        total.saved_moves += moves - hit.turn + 1;
    }
}

}  // namespace xiaqi
