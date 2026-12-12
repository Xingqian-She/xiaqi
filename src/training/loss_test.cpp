#include "training/training_test_data.h"

namespace xiaqi {
namespace {
using namespace training_test;

ModelOutput zero_predictions(const TrainingBatch& batch) {
    return {{}, torch::zeros_like(batch.policy_target).requires_grad_(true),
            torch::zeros_like(batch.value_target).requires_grad_(true),
            torch::zeros_like(batch.value_target).requires_grad_(true)};
}

TEST_CASE("four moves give the hand-computed three losses counts and score errors in points") {
    auto batch = window_batch(test_games::four_moves(), 2, 3);
    auto counts = count_labels(batch);
    CHECK(counts.total == std::array<int64_t,3>{1,3,3});
    CHECK(counts.by_depth[Policy] == std::vector<int64_t>{1,0,0,0});
    CHECK(counts.by_depth[Value] == std::vector<int64_t>{1,1,1,0});
    CHECK(counts.by_depth[Score] == counts.by_depth[Value]);
    auto p = zero_predictions(batch);
    auto rows = loss_for_rows(p,batch,0,1,counts);
    auto metrics = summarize_losses(counts,rows.sums);
    CHECK(close(metrics.heads[Policy].full.mean, std::log(82.)));
    CHECK(close(metrics.heads[Value].full.mean, 1));
    CHECK(close(metrics.heads[Score].full.mean, .245));
    CHECK(close(metrics.total_loss, std::log(82.) + 1 + .0245));
    CHECK(close(rows.loss.item<double>(), metrics.total_loss));
    CHECK(close(metrics.score_mae_points.value(), 7));
    rows.loss.backward();
    CHECK(p.v.grad()[0][0].item<float>() > 0);
    CHECK(p.v.grad()[0][1].item<float>() < 0);
    CHECK(p.v.grad()[0][3].item<float>() == 0);
    CHECK(p.logits.grad()[0][1].count_nonzero().item<int>() == 0);
    CHECK(p.d.grad()[0][3].item<float>() == 0);

    p.logits = torch::arange(82,torch::kFloat32).expand_as(p.logits);
    p.d = torch::full_like(p.d, 3);
    auto changed = summarize_losses(counts, loss_for_rows(p,batch,0,1,counts).sums);
    auto logp = p.logits[0][0].log_softmax(-1);
    CHECK(close(changed.heads[Policy].full.mean, -.9 * logp[81].item<double>() - .1 * logp[31].item<double>()));
    CHECK(close(changed.heads[Score].by_depth[0].mean, 3.7 - .5));
}

TEST_CASE("the last nonterminal output learns the next roots visits including at K zero") {
    for (int K : {0,1}) {
        auto batch = window_batch(test_games::truncated_passes(),0,K);
        auto counts = count_labels(batch);
        REQUIRE(counts.total[Policy] == K+1);
        auto p = zero_predictions(batch);
        loss_for_rows(p,batch,0,1,counts).loss.backward();
        auto grad = p.logits.grad()[0][K];
        CHECK(grad[0].item<float>() < 0);
        if (K == 1) {
            CHECK(batch.actions[0][0].item<int>() == kPass);
            CHECK(close(grad[0].item<float>(), (1./82 - 1)/2));
            CHECK(grad[kPass].item<float>() > 0);
        }
    }
}

TEST_CASE("resignation has no score gradient and a scored draw supervises zero") {
    auto b = example_batch(false);
    auto counts = count_labels(b);
    auto p = zero_predictions(b);
    auto rows = loss_for_rows(p,b,0,4,counts);
    rows.loss.backward();
    CHECK_FALSE(p.d.grad().defined());
    CHECK_FALSE(p.logits.grad().defined());
    auto metrics = summarize_losses(counts, rows.sums);
    CHECK(metrics.heads[Score].full.count == 0);
    CHECK(metrics.heads[Score].full.mean == 0);
    CHECK_FALSE(metrics.score_mae_points);
    auto draw = window_batch({.game_id=9,.rules={.komi=0},.move_count=2,.black_result=0,.record_text="81\n81"},0,2);
    counts = count_labels(draw);
    auto scored = loss_for_rows(zero_predictions(draw), draw, 0, 1, counts);
    CHECK(counts.total[Score] == 3);
    CHECK(summarize_losses(counts,scored.sums).score_mae_points == 0.);
}

TEST_CASE("two mixed mini-batches of 32 divide score Huber only by scored positions") {
    ReplayBuffer pool({64,1});
    std::vector<GameRecord> games;
    for (int id = 1; id <= 64; ++id) {
        const bool scored = id % 5 == 0;
        games.push_back({.game_id=id,.rules={.komi=74,.max_moves=scored ? 1 : 163},
            .move_count=1,.black_result=1,.end_reason=scored ? EndReason::MoveLimit : EndReason::Resignation,
            .record_text="0 0:400"});
    }
    REQUIRE(pool.add_games(games).accepted.size() == 64);
    std::mt19937_64 rng(2);
    auto b = pool.sample_batch(64,1,rng,{.min_policy_visits=400});
    auto counts = count_labels(b);
    REQUIRE(counts.total == std::array<int64_t,3>{64,128,24});
    auto p = zero_predictions(b);
    torch::Tensor sums;
    for (int first : {0,32}) {
        ModelOutput part{{},p.logits.narrow(0,first,32),p.v.narrow(0,first,32),p.d.narrow(0,first,32)};
        auto block = loss_for_rows(part,b,first,32,counts);
        block.loss.backward();
        sums = sums.defined() ? sums + block.sums : block.sums;
    }
    CHECK(close(summarize_losses(counts,sums).heads[Score].full.mean,.245));
    CHECK(p.d.grad().masked_select(~b.score_mask).count_nonzero().item<int>() == 0);
    CHECK(close(p.d.grad().abs().sum().item<double>(), .1*.7));
}

}  // namespace
}  // namespace xiaqi
