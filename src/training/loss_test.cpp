#include "training/training_test_data.h"
#include <limits>

namespace xiaqi {
namespace {
using namespace training_test;

ModelOutput zero_predictions(const TrainingBatch& batch) {
    return {torch::zeros_like(batch.policy_target).requires_grad_(true),
            torch::zeros_like(batch.value_target).requires_grad_(true)};
}

TEST_CASE("each board uses its own pass column and turn targets for the loss") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        BoardSize size{n};
        const auto pass = std::to_string(n*n);
        const auto batch = window_batch({.game_id=1, .rules={size}, .move_count=2, .black_result=-1,
                                         .record_text=pass+" "+pass+":1\n"+pass}, 0, 2);
        const auto counts = count_labels(batch);
        CHECK(counts.total == std::array<int64_t,HeadCount>{1,3});
        auto p = zero_predictions(batch);
        auto rows = loss_for_rows(p, batch, 0, 1, counts);
        CHECK(close(rows.loss.item<double>(), std::log(n*n+1.)+1));
        rows.loss.backward();
        CHECK(close(p.logits.grad()[0][0][n*n].item<double>(), 1./(n*n+1)-1));
        CHECK(p.v.grad()[0][0].item<float>() > 0);
        CHECK(p.v.grad()[0][1].item<float>() < 0);
        CHECK(p.v.grad()[0][2].item<float>() > 0);
        p.logits = p.logits.narrow(-1, 0, n*n);
        CHECK_THROWS_AS(loss_for_rows(p, batch, 0, 1, counts), std::invalid_argument);
    }
}

TEST_CASE("only supervised positions through the actual prefix can contribute labels") {
    auto batch = window_batch(test_games::four_moves(), 2, 3);
    REQUIRE(batch.action_lengths[0].item<int64_t>() == 2);
    SECTION("value in right padding") { batch.value_mask[0][3] = true; }
    SECTION("policy in right padding") {
        batch.policy_mask[0][3] = true;
        batch.policy_target[0][3][0] = 1;
    }
    SECTION("empty distribution") { batch.policy_target[0][0].zero_(); }
    SECTION("negative mass with unit sum") {
        batch.policy_target[0][0].zero_();
        batch.policy_target[0][0][0] = -.25;
        batch.policy_target[0][0][1] = 1.25;
    }
    SECTION("nonfinite policy") { batch.policy_target[0][0][0] = std::numeric_limits<float>::quiet_NaN(); }
    SECTION("invalid outcome") { batch.value_target[0][2] = 2; }
    SECTION("ignored targets may contain arbitrary values") {
        batch.policy_target[0][1].fill_(std::numeric_limits<float>::quiet_NaN());
        batch.value_target[0][3] = std::numeric_limits<float>::infinity();
        const auto counts = count_labels(batch);
        CHECK(counts.total == std::array<int64_t,HeadCount>{1,3});
        auto rows = loss_for_rows(zero_predictions(batch), batch, 0, 1, counts);
        CHECK(close(rows.loss.item<double>(), std::log(82.) + 1));
        return;
    }
    CHECK_THROWS_AS(count_labels(batch), std::invalid_argument);
}

TEST_CASE("four moves give the hand-computed policy and value losses and gradients") {
    auto batch = window_batch(test_games::four_moves(), 2, 3);
    auto counts = count_labels(batch);
    CHECK(counts.total == std::array<int64_t,HeadCount>{1,3});
    CHECK(counts.by_depth[Policy] == std::vector<int64_t>{1,0,0,0});
    CHECK(counts.by_depth[Value] == std::vector<int64_t>{1,1,1,0});
    auto p = zero_predictions(batch);
    auto rows = loss_for_rows(p,batch,0,1,counts);
    auto metrics = summarize_losses(counts,rows.sums);
    CHECK(close(metrics.heads[Policy].full.mean, std::log(82.)));
    CHECK(close(metrics.heads[Value].full.mean, 1));
    CHECK(close(metrics.total_loss,std::log(82.)+1));
    CHECK(close(rows.loss.item<double>(), metrics.total_loss));
    rows.loss.backward();
    CHECK(p.v.grad()[0][0].item<float>() > 0);
    CHECK(p.v.grad()[0][1].item<float>() < 0);
    CHECK(p.v.grad()[0][3].item<float>() == 0);
    CHECK(p.logits.grad()[0][1].count_nonzero().item<int>() == 0);

    p.logits = torch::arange(82,torch::kFloat32).expand_as(p.logits);
    auto changed = summarize_losses(counts, loss_for_rows(p,batch,0,1,counts).sums);
    auto logp = p.logits[0][0].log_softmax(-1);
    CHECK(close(changed.heads[Policy].full.mean, -.9 * logp[81].item<double>() - .1 * logp[31].item<double>()));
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
            CHECK(batch.actions[0][0].item<int>() == kBoard9.pass());
            CHECK(close(grad[0].item<float>(), (1./82 - 1)/2));
            CHECK(grad[kBoard9.pass()].item<float>() > 0);
        }
    }
}

TEST_CASE("value supervision includes resignation and draws even without a policy target") {
    auto check = [](const TrainingBatch& batch, double expected) {
        auto counts = count_labels(batch);
        REQUIRE(counts.total[Policy] == 0);
        REQUIRE(counts.total[Value] > 0);
        auto p = zero_predictions(batch);
        auto block = loss_for_rows(p, batch, 0, batch.actions.size(0), counts);
        block.loss.backward();
        CHECK(p.v.grad().defined());
        CHECK_FALSE(p.logits.grad().defined());
        const auto metrics = summarize_losses(counts, block.sums);
        CHECK(metrics.total_loss == expected);
    };
    check(example_batch(false), 1.);
    auto draw = window_batch({.game_id=9, .rules={.board_size = kBoard9, .komi=0}, .move_count=2,
                              .black_result=0, .record_text="81\n81"}, 0, 2);
    check(draw, 0.);
}

TEST_CASE("masked values do not enter the loss, empty blocks do not contribute a gradient") {
    auto batch = example_batch();
    batch.value_mask.zero_();
    batch.policy_mask.zero_();
    batch.policy_mask[3][0] = true;
    batch.policy_target[3][0].zero_();
    batch.policy_target[3][0][0] = 1;
    auto counts = count_labels(batch);
    auto p = zero_predictions(batch);
    p.v = torch::full_like(p.v, std::numeric_limits<float>::quiet_NaN()).requires_grad_(true);
    auto block = [&](int first) {
        ModelOutput part{p.logits.narrow(0,first,2), p.v.narrow(0,first,2)};
        return loss_for_rows(part, batch, first, 2, counts);
    };
    const auto empty = block(0);
    CHECK_FALSE(empty.loss.defined());
    CHECK(empty.sums.count_nonzero().item<int>() == 0);
    auto last = block(2);
    CHECK(close(last.loss.item<double>(), std::log(82.)));
    last.loss.backward();
    CHECK_FALSE(p.v.grad().defined());
    CHECK(close(p.logits.grad()[3][0][0].item<float>(), 1./82 - 1));
}

}  // namespace
}  // namespace xiaqi
