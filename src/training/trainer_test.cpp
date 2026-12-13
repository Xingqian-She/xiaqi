#include "training/training_test_data.h"
#include <algorithm>

namespace xiaqi {
namespace {
using namespace training_test;

TEST_CASE("one full backward and row accumulation agree on gradients metrics and one update") {
    auto whole = fresh(), split = fresh();
    auto batch = example_batch();
    SECTION("sampled row order") {}
    SECTION("reversed row order") {
        for (auto field : {&TrainingBatch::root_observation, &TrainingBatch::actions, &TrainingBatch::action_lengths,
                           &TrainingBatch::policy_target, &TrainingBatch::value_target, &TrainingBatch::score_target, &TrainingBatch::score_offset,
                           &TrainingBatch::policy_mask, &TrainingBatch::value_mask, &TrainingBatch::score_mask})
            batch.*field = (batch.*field).flip({0});
        std::ranges::reverse(batch.starts);
        std::ranges::reverse(batch.symmetries);
    }
    REQUIRE(count_labels(batch).total == std::array<int64_t,HeadCount>{1,8,2,2,2,2});
    auto a = backward_batch(whole.model(), batch, 4);
    auto b = backward_batch(split.model(), batch, 2);
    same_metrics(a,b);
    same_models(whole.model(),split.model(),true);
    a = whole.train_step(batch,4);
    b = split.train_step(batch,2);
    CHECK(a.model_step == 1);
    CHECK(a.clipped);
    same_metrics(a,b);
    same_progress(whole,split);
    for (const auto& [name,m] : whole.optimizer_snapshot().moments) CHECK(m.step == 1);
}

TEST_CASE("one pool draw is exactly the fixed-batch entry including RNG and augmentation") {
    auto pool = example_pool();
    std::mt19937_64 right;
    auto a = fresh(), b = fresh();
    const auto& left = a.sampler();
    auto x = a.sample_and_train(pool,{4,2,2,600});
    auto batch = pool.sample_batch(4,2,right,{.augment_symmetries=true,.min_policy_visits=600});
    auto y = b.train_step(batch,2);
    CHECK(left == right);
    same_metrics(x,y);
    same_progress(a,b);

    auto before = left;
    CHECK_THROWS_AS(a.sample_and_train(pool,{4,2,3,600}), std::invalid_argument);
    CHECK_THROWS_AS(a.sample_and_train(pool,{8,2,2,600}), std::invalid_argument);
    ReplayBuffer unready({8,8});
    CHECK_THROWS_AS(a.sample_and_train(unready,{4,2,2,600}), std::logic_error);
    CHECK(left == before);
    CHECK(a.model_step() == 1);
}

TEST_CASE("invalid later mini-batch discards partial gradients and can retry from the same state") {
    auto a = fresh(), baseline = fresh();
    auto good = example_batch(), invalid = good;
    invalid.actions = good.actions.clone();
    invalid.actions[3][0] = 82;
    CHECK_THROWS_AS(a.train_step(invalid,2), std::invalid_argument);
    REQUIRE(a.optimizer_location() == OptimizerLocation::Fresh);
    CHECK(a.model_step() == 0);
    for (auto& p : a.model().parameters()) CHECK_FALSE(p.grad().defined());
    a.train_step(good,2);
    baseline.train_step(good,2);
    same_progress(a, baseline);
}

TEST_CASE("a fully masked head pauses AdamW decay steps and both moments and resumes at its own age") {
    auto trainer = fresh();
    auto scored = example_batch(), fast = example_batch(false);
    trainer.train_step(scored,2);
    auto first = trainer.optimizer_snapshot();
    std::map<std::string,torch::Tensor> before;
    for (auto& p : trainer.model().named_parameters()) before[p.key()] = p.value().detach().clone();
    auto metrics = trainer.train_step(fast,2);
    CHECK_FALSE(metrics.score_mae_points);
    auto paused = trainer.optimizer_snapshot();
    for (auto& p : trainer.model().named_parameters()) {
        CAPTURE(p.key());
        auto& a = first.moments.at(p.key());
        auto& b = paused.moments.at(p.key());
        if (p.key().starts_with("policy.") || p.key().starts_with("score.") || p.key().starts_with("belief.")) {
            CHECK_FALSE(p.value().grad().defined());
            CHECK(torch::equal(p.value(),before.at(p.key())));
            CHECK(b.step == a.step);
            CHECK(torch::equal(a.first,b.first));
            CHECK(torch::equal(a.second,b.second));
        } else {
            CHECK(p.value().grad().defined());
            CHECK(b.step == 2);
        }
    }
    auto p = trainer.model().named_parameters();
    CHECK(p["value.second.weight"].grad().norm().item<float>() > 0);
    CHECK(p["encoder.stem.input.weight"].grad().norm().item<float>() > 0);
    trainer.train_step(scored,2);
    for (auto& [name,m] : trainer.optimizer_snapshot().moments)
        CHECK(m.step == paused.moments.at(name).step + 1);
}

TEST_CASE("fast scored starts fill the pool and pause only the policy history during warmup") {
    ReplayBuffer pool({4,4});
    for (int id = 1; id <= 4; ++id) {
        GameRecord fast{.game_id=id, .rules={.max_moves=1}, .move_count=1, .black_result=1,
                        .end_reason=EndReason::MoveLimit, .record_text="0 0:100"};
        REQUIRE(pool.add_games(std::array{fast}).status.ready == (id == 4));
    }
    auto cold = fresh();
    cold.sample_and_train(pool, {4,1,2,600});
    auto cold_state = cold.optimizer_snapshot();
    for (const auto& p : cold.model().named_parameters()) {
        if (p.key().starts_with("policy.")) {
            CHECK_FALSE(p.value().grad().defined());
            CHECK_FALSE(cold_state.moments.contains(p.key()));
        }
    }
    auto trainer = fresh(torch::kCPU,41,{.warmup_steps=30});
    auto scored = example_batch();
    trainer.train_step(scored,2);
    std::map<std::string,torch::Tensor> policy;
    for (const auto& p : trainer.model().named_parameters())
        if (p.key().starts_with("policy.")) policy[p.key()] = p.value().detach().clone();
    auto before = trainer.optimizer_snapshot();
    auto step = trainer.sample_and_train(pool,{4,1,2,600});
    CHECK(step.learning_rate == 2e-4 * (2./30));
    CHECK(step.heads[Policy].full.count == 0);
    CHECK(step.heads[Policy].full.mean == 0);
    CHECK(step.heads[ScoreMean].full.count == 8);
    CHECK(step.heads[Value].full.count == 8);
    auto after = trainer.optimizer_snapshot();
    for (const auto& p : trainer.model().named_parameters()) {
        const auto& a = before.moments.at(p.key());
        const auto& b = after.moments.at(p.key());
        if (p.key().starts_with("policy.")) {
            CHECK_FALSE(p.value().grad().defined());
            CHECK(torch::equal(p.value(),policy.at(p.key())));
            CHECK(b.step == a.step);
            CHECK(torch::equal(b.first,a.first));
            CHECK(torch::equal(b.second,a.second));
        } else {
            CHECK(p.value().grad().defined());
            CHECK(b.step == a.step+1);
        }
    }
    trainer.train_step(scored,2);
    auto resumed = trainer.optimizer_snapshot();
    for (const auto& [name,p] : policy) CHECK(resumed.moments.at(name).step == 2);
}

}  // namespace
}  // namespace xiaqi
