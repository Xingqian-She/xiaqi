#pragma once

#include "model/test_config.h"
#include "training/trainer.h"
#include "training_window/test_games.h"
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace xiaqi::training_test {

inline TrainingBatch window_batch(const GameRecord& record, int t, int K) {
    auto w = make_training_window(replay_game(record), t, K);
    return {.starts = {{record.game_id,t}}, .root_observation = w.root_observation.unsqueeze(0),
            .actions = w.actions.unsqueeze(0), .action_lengths = torch::tensor({w.action_length},torch::kInt64),
            .policy_target = w.policy_target.unsqueeze(0), .value_target = w.value_target.unsqueeze(0),
            .policy_mask = w.policy_mask.unsqueeze(0), .value_mask = w.value_mask.unsqueeze(0),
            .score_target = w.score_target.unsqueeze(0), .score_offset = w.score_offset.unsqueeze(0), .score_mask = w.score_mask.unsqueeze(0),
            .symmetries = {BoardSymmetry::Identity}};
}

inline ReplayBuffer example_pool(bool with_score = true) {
    std::vector<GameRecord> games;
    for (int id = 1; id <= 4; ++id) {
        if (id == 1 && with_score) {
            games.push_back({.game_id = id, .rules = {.max_moves = 1}, .move_count = 1, .black_result = 1,
                             .end_reason = EndReason::MoveLimit, .record_text = "0 0:450 81:150"});
        } else {
            games.push_back({.game_id = id, .move_count = 1, .black_result = 1,
                             .end_reason = EndReason::Resignation, .record_text = "2 2:100"});
        }
    }
    ReplayBuffer pool({4,4});
    REQUIRE(pool.add_games(games).accepted.size() == 4);
    return pool;
}

inline TrainingBatch example_batch(bool with_score = true) {
    std::mt19937_64 rng(413);
    return example_pool(with_score).sample_batch(4, 2, rng, {.augment_symmetries = true, .min_policy_visits = 600});
}

inline Trainer fresh(torch::Device device = torch::kCPU, int seed = 41, AdamWSettings options = {}) {
    torch::manual_seed(seed);
    return Trainer(test_model::small(), device, options);
}

inline void same_tensor(const torch::Tensor& a, const torch::Tensor& b) {
    REQUIRE(a.defined() == b.defined());
    if (a.defined()) {
        REQUIRE(a.device() == b.device());
        REQUIRE(a.sizes() == b.sizes());
        REQUIRE(torch::allclose(a, b, 1e-4, 1e-5));
    }
}

inline void same_models(const MuZeroModel& a, const MuZeroModel& b, bool gradients = false) {
    auto other = b.named_parameters();
    for (const auto& p : a.named_parameters()) {
        CAPTURE(p.key());
        same_tensor(gradients ? p.value().grad() : p.value(), gradients ? other[p.key()].grad() : other[p.key()]);
    }
}

inline void same_history(const AdamWSnapshot& a, const AdamWSnapshot& b) {
    REQUIRE(a.groups.size() == b.groups.size());
    for (size_t i = 0; i < a.groups.size(); ++i) {
        REQUIRE(a.groups[i].options == b.groups[i].options);
        REQUIRE(a.groups[i].actual_lr == b.groups[i].actual_lr);
        REQUIRE(a.groups[i].names == b.groups[i].names);
    }
    REQUIRE(a.moments.size() == b.moments.size());
    for (const auto& [name, m] : a.moments) {
        CAPTURE(name);
        const auto& other = b.moments.at(name);
        REQUIRE(m.step == other.step);
        same_tensor(m.first, other.first);
        same_tensor(m.second, other.second);
        same_tensor(m.max_second, other.max_second);
    }
}

inline void same_progress(const Trainer& a, const Trainer& b) {
    CHECK(a.model_step() == b.model_step());
    same_models(a.model(), b.model());
    same_history(a.optimizer_snapshot(), b.optimizer_snapshot());
}

inline bool close(double a, double b) { return std::abs(a - b) <= 1e-5 + 1e-4 * std::abs(b); }

inline void same_metrics(const TrainMetrics& a, const TrainMetrics& b) {
    REQUIRE(a.model_step == b.model_step);
    REQUIRE(a.learning_rate == b.learning_rate);
    REQUIRE(a.clipped == b.clipped);
    CHECK(close(a.gradient_norm, b.gradient_norm));
    CHECK(close(a.total_loss, b.total_loss));
    for (auto field : {&TrainMetrics::score_mae_points,&TrainMetrics::score_rmse_points,
                       &TrainMetrics::mean_gap_points,&TrainMetrics::stdev_gap_points,&TrainMetrics::predicted_stdev_points}) {
        REQUIRE((a.*field).has_value() == (b.*field).has_value());
        if (a.*field) CHECK(close(*(a.*field),*(b.*field)));
    }
    for (int h = 0; h < HeadCount; ++h) {
        const auto& x = a.heads[h];
        const auto& y = b.heads[h];
        CHECK(x.full.count == y.full.count);
        CHECK(close(x.full.mean, y.full.mean));
        REQUIRE(x.by_depth.size() == y.by_depth.size());
        for (size_t i = 0; i < x.by_depth.size(); ++i) {
            CHECK(x.by_depth[i].count == y.by_depth[i].count);
            CHECK(close(x.by_depth[i].mean, y.by_depth[i].mean));
        }
    }
}

}  // namespace xiaqi::training_test
