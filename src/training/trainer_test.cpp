#include "training/training_test_data.h"

namespace xiaqi {
namespace {
using namespace training_test;

TEST_CASE("one full backward and row accumulation agree on gradients metrics and one update") {
    auto whole = fresh(), split = fresh();
    auto batch = example_batch();
    REQUIRE(count_labels(batch).total == std::array<int64_t,3>{1,8,2});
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
    std::mt19937_64 left(9), right(9);
    auto a = fresh(), b = fresh();
    auto x = a.sample_and_train(pool,left,{4,2,2,400});
    auto batch = pool.sample_batch(4,2,right,{.augment_symmetries=true,.min_policy_visits=400});
    auto y = b.train_step(batch,2);
    CHECK(left == right);
    same_metrics(x,y);
    same_progress(a,b);

    auto before = left;
    CHECK_THROWS_AS(a.sample_and_train(pool,left,{4,2,3,400}), std::invalid_argument);
    CHECK_THROWS_AS(a.sample_and_train(pool,left,{8,2,2,400}), std::invalid_argument);
    ReplayBuffer unready({8,8});
    CHECK_THROWS_AS(a.sample_and_train(unready,left,{4,2,2,400}), std::logic_error);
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
        if (p.key().starts_with("policy.") || p.key().starts_with("score.")) {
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

}  // namespace
}  // namespace xiaqi
