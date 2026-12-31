#include "training/training_test_data.h"
#include "checkpoint/test_directory.h"
#include <limits>

namespace xiaqi {
namespace {
using namespace training_test;

constexpr BoardSize thirteen{13}, nineteen{19};
constexpr std::array plan{PoolBatch{thirteen, {4,2,2,600}}, PoolBatch{nineteen, {4,2,1,300}}};

ReplayPools joint_pools() {
    ReplayPools pools(std::array{ReplayPoolSpec{thirteen,{8,4}}, ReplayPoolSpec{nineteen,{8,4}}});
    ImportReport report;
    for (int id : {1,2}) {
        pools.add_game({.game_id=id, .rules={thirteen}, .move_count=2, .black_result=-1,
                        .record_text="169 169:600\n169 169:600"}, report);
    }
    for (int id : {3,4,5,6}) {
        pools.add_game({.game_id=id, .rules={nineteen}, .move_count=1, .black_result=1,
                        .end_reason=EndReason::Resignation, .record_text=id <= 4 ? "0 0:300" : "1 1:100"}, report);
    }
    REQUIRE(report.accepted.size() == 6);
    return pools;
}

// 独立对照：保留两次整批前向的计算图，用手算的两个分母构造一个标量，只反向一次。
torch::Tensor reference_loss(PolicyValueModel& model, const TrainingBatch& batch) {
    auto out = model.forward(batch.root_observation, batch.actions, batch.action_lengths);
    auto policy = -(batch.policy_target * out.logits.log_softmax(-1)).sum(-1);
    auto value = (out.v - batch.value_target).square();
    return policy.masked_select(batch.policy_mask).sum() / 8 + value.masked_select(batch.value_mask).sum() / 18;
}

TEST_CASE("two board sizes use full-step denominators and clip and update only once") {
    auto pools = joint_pools();
    auto reference = fresh(), whole = fresh(), split = fresh();
    auto rng = split.sampler();
    const auto a = pools.at(thirteen).sample_batch(4,2,rng,{true,600});
    const auto b = pools.at(nineteen).sample_batch(4,2,rng,{true,300});
    const std::array full{BatchView{a,4}, BatchView{b,4}};
    const std::array chunks{BatchView{a,2}, BatchView{b,1}};
    REQUIRE(count_labels(a).total == std::array<int64_t,HeadCount>{6,10});
    REQUIRE(count_labels(b).total == std::array<int64_t,HeadCount>{2,8});

    auto zero = fresh();
    {
        torch::NoGradGuard guard;
        auto params = zero.model().named_parameters();
        params["policy.point.weight"].zero_();
        params["policy.pass.weight"].zero_();
        params["value.second.weight"].zero_();
    }
    const auto hand = backward_batches(zero.model(), chunks);
    CHECK(close(hand.total_loss, (6 * std::log(170.) + 2 * std::log(362.)) / 8 + 1));
    REQUIRE(hand.batches.size() == 2);
    CHECK(close(hand.batches[0].total_loss, std::log(170.) + 1));
    CHECK(close(hand.batches[1].total_loss, std::log(362.) + 1));

    auto expected = reference_loss(reference.model(), a) + reference_loss(reference.model(), b);
    expected.backward();
    auto x = backward_batches(whole.model(), full);
    auto y = backward_batches(split.model(), chunks);
    CHECK(close(x.total_loss, expected.item<double>()));
    same_metrics(x, y);
    same_models(reference.model(), whole.model(), true);
    same_models(reference.model(), split.model(), true);
    const auto norm = clip_global_norm(reference.model().parameters());
    REQUIRE(norm > kMaxGradientNorm);

    int backwards = 0;
    split.model().named_parameters()["value.second.weight"].register_hook([&](const torch::Tensor&) { ++backwards; });
    const auto before = split.origin().version;
    const TrainingProgress progress{6,1};
    x = whole.train_step(full);
    y = split.sample_and_train(pools, plan, progress);
    CHECK(backwards == 6);
    CHECK(y.clipped);
    CHECK(close(y.gradient_norm, norm));
    CHECK(y.model_step == 1);
    CHECK(split.origin().version != before);
    CHECK(split.origin().progress == progress);
    CHECK(split.sampler() == rng);
    CHECK(whole.sampler() == std::mt19937_64{});
    same_metrics(x,y);
    same_model_and_optimizer(whole,split);
    for (const auto& [name,m] : split.optimizer_snapshot().moments) CHECK(m.step == 1);
}

TrainingBatch four_starts(BoardSize size, int k) {
    GameRecord game{.game_id=size.side(), .rules={size}, .move_count=9, .black_result=1,
                    .end_reason=EndReason::Resignation};
    for (int i = 0; i < game.move_count; ++i) {
        if (i) game.record_text += "\n";
        game.record_text += std::to_string(i) + " " + std::to_string(i) + ":10";
    }
    auto batch = window_batch(game,0,k);
    for (int t : {1,2,3}) {
        auto row = window_batch(game,t,k);
        for (auto field : {&TrainingBatch::root_observation, &TrainingBatch::actions, &TrainingBatch::action_lengths,
                           &TrainingBatch::policy_target, &TrainingBatch::value_target,
                           &TrainingBatch::policy_mask, &TrainingBatch::value_mask})
            batch.*field = torch::cat({batch.*field,row.*field});
        batch.starts.push_back(row.starts[0]);
        batch.symmetries.push_back(row.symmetries[0]);
    }
    return batch;
}

TEST_CASE("short and long unrolls align at ROOT even when the longest batch comes last") {
    auto short_batch = four_starts(nineteen,2), long_batch = four_starts(kBoard9,5);
    auto whole = fresh(), split = fresh();
    const std::array full{BatchView{short_batch,4}, BatchView{long_batch,4}};
    const std::array chunks{BatchView{short_batch,1}, BatchView{long_batch,2}};
    const auto metrics = backward_batches(split.model(), chunks);
    same_metrics(backward_batches(whole.model(), full), metrics);
    same_models(whole.model(),split.model(),true);
    REQUIRE(metrics.batches.size() == 2);
    for (auto h : {Policy,Value}) {
        const auto& shorter = metrics.batches[0].heads[h];
        const auto& longer = metrics.batches[1].heads[h];
        REQUIRE(shorter.by_depth.size() == 3);
        REQUIRE(longer.by_depth.size() == 6);
        REQUIRE(metrics.heads[h].by_depth.size() == 6);
        CHECK(metrics.heads[h].full.count == 36);
        CHECK(close(metrics.heads[h].full.mean, (shorter.full.mean + 2*longer.full.mean)/3));
        for (size_t d = 0; d < 6; ++d) {
            const auto& depth = metrics.heads[h].by_depth[d];
            CHECK(depth.count == (d < 3 ? 8 : 4));
            const auto expected = d < 3 ? (shorter.by_depth[d].mean + longer.by_depth[d].mean)/2 : longer.by_depth[d].mean;
            CHECK(close(depth.mean, expected));
        }
    }
    same_metrics(whole.train_step(full),split.train_step(chunks));
    same_model_and_optimizer(whole,split);
}

TEST_CASE("one selected pool matches the original sampler and joint sampling resumes at the next draw") {
    auto pools = joint_pools();
    auto a = fresh(), b = fresh();
    auto one = std::span(plan).last(1);
    same_metrics(a.sample_and_train(pools.at(nineteen), plan[1].options), b.sample_and_train(pools, one));
    CHECK(a.sampler() == b.sampler());
    same_model_and_optimizer(a,b);
    const TrainingProgress progress{6,1};
    a.sample_and_train(pools,plan,progress);
    test_checkpoint::Directory directory;
    auto saved = a.save_checkpoint(directory.path/"joint.pt");
    b.load_checkpoint(saved.path);
    CHECK(b.origin() == a.origin());
    CHECK(b.sampler() == a.sampler());
    same_metrics(a.sample_and_train(pools,plan), b.sample_and_train(pools,plan));
    CHECK(a.origin().progress == progress);
    CHECK(b.origin().progress == progress);
    CHECK(b.sampler() == a.sampler());
    same_model_and_optimizer(a,b);
}

TEST_CASE("fixed batches retain progress and invalid progress cannot consume a draw") {
    auto pools = joint_pools();
    auto trainer = fresh();
    const TrainingProgress progress{6,1};
    trainer.sample_and_train(pools,plan,progress);
    auto rng = trainer.sampler();
    auto batch = pools.at(thirteen).sample_batch(4,2,rng);
    trainer.train_step(batch,2);
    CHECK(trainer.origin().progress == progress);
    const auto before = trainer.origin();
    const auto draws = trainer.sampler();
    for (TrainingProgress bad : {TrainingProgress{5,1}, {6,0}, {6,3}}) {
        CHECK_THROWS_AS(trainer.sample_and_train(pools.at(thirteen),plan[0].options,bad), std::invalid_argument);
        CHECK(trainer.sampler() == draws);
        CHECK(trainer.origin() == before);
        CHECK(trainer.model_step() == 2);
    }
}

TEST_CASE("a policy label in either pool supervises the head and a fully masked step pauses its history") {
    auto pools = joint_pools();
    auto trainer = fresh(torch::kCPU,41,{.warmup_steps=4});
    auto only_first = plan, only_second = plan;
    only_first[1].options.min_policy_visits = 600;
    only_second[0].options.min_policy_visits = 601;
    auto neither = std::array{only_second[0],only_first[1]};
    auto first = trainer.sample_and_train(pools, only_first);
    CHECK(first.heads[Policy].full.count == 6);
    auto history = trainer.optimizer_snapshot();
    std::map<std::string,torch::Tensor> before;
    for (auto& p : trainer.model().named_parameters()) before[p.key()] = p.value().detach().clone();
    const auto empty = trainer.sample_and_train(pools, neither);
    CHECK(empty.heads[Policy].full.count == 0);
    CHECK(empty.heads[Value].full.count == 18);
    CHECK(close(empty.total_loss, empty.heads[Value].full.mean));
    auto paused = trainer.optimizer_snapshot();
    for (auto& p : trainer.model().named_parameters()) {
        CAPTURE(p.key());
        if (p.key().starts_with("policy.")) {
            CHECK_FALSE(p.value().grad().defined());
            CHECK(torch::equal(before.at(p.key()), p.value()));
            const auto& old = history.moments.at(p.key());
            const auto& now = paused.moments.at(p.key());
            CHECK(old.step == now.step);
            CHECK(torch::equal(old.first,now.first));
            CHECK(torch::equal(old.second,now.second));
        } else {
            CHECK(paused.moments.at(p.key()).step == 2);
        }
    }
    const auto last = trainer.sample_and_train(pools,only_second);
    CHECK(last.heads[Policy].full.count == 2);
    CHECK(last.learning_rate == 2e-4 * .75);
    CHECK(trainer.optimizer_snapshot().moments.at("policy.point.weight").step == 2);
}

TEST_CASE("invalid or undersupplied plans leave the sampler and progress untouched") {
    const auto pools = joint_pools();
    auto trainer = fresh();
    const auto rng = trainer.sampler();
    const auto origin = trainer.origin();
    const TrainingProgress progress{6,1};
    auto missing = plan;
    missing[1].options.batch_size = 5;
    auto invalid = missing;
    invalid[0].options.unroll = -1;
    CHECK_THROWS_AS(trainer.sample_and_train(pools,missing,progress), std::logic_error);
    CHECK_THROWS_AS(trainer.sample_and_train(pools,invalid,progress), std::invalid_argument);
    CHECK_THROWS_AS(trainer.sample_and_train(pools,std::array{plan[0],plan[0]},progress), std::invalid_argument);
    CHECK_THROWS_AS(trainer.train_step(std::span<const BatchView>{}), std::invalid_argument);
    CHECK(trainer.sampler() == rng);
    CHECK(trainer.origin() == origin);
    CHECK(trainer.model_step() == 0);
    CHECK(trainer.optimizer_location() == OptimizerLocation::Fresh);
}

TEST_CASE("failure before backward on the second pool discards the first gradient and both draws") {
    auto pools = joint_pools();
    auto trainer = fresh(), baseline = fresh();
    for (auto* t : {&trainer,&baseline}) t->sample_and_train(pools,plan,TrainingProgress{6,1});
    auto retry = plan;
    retry[0].options = {4,2,4,601};
    retry[1].options.mini_batch_size = 4;  // 首块必含策略标签，不依赖抽样行序。
    const auto origin = trainer.origin();
    const auto rng = trainer.sampler();
    int backwards = 0;
    auto params = trainer.model().named_parameters();
    params["value.second.weight"].register_hook([&](const torch::Tensor&) { ++backwards; });
    // 首池仅胜负有效。临时破坏 pass 权重，只有第二池第一次使用策略监督时才会触发非有限损失。
    auto pass_weight = params["policy.pass.weight"].detach();
    auto saved = pass_weight.clone();
    pass_weight.fill_(std::numeric_limits<float>::quiet_NaN());
    const TrainingProgress next{7,2};
    CHECK_THROWS_AS(trainer.sample_and_train(pools,retry,next), std::runtime_error);
    REQUIRE(backwards == 1);
    CHECK(pass_weight.isnan().all().item<bool>());
    pass_weight.copy_(saved);
    CHECK(trainer.origin() == origin);
    CHECK(trainer.sampler() == rng);
    for (auto& p : trainer.model().parameters()) CHECK_FALSE(p.grad().defined());
    same_model_and_optimizer(trainer,baseline);
    same_metrics(trainer.sample_and_train(pools,retry,next), baseline.sample_and_train(pools,retry,next));
    CHECK(trainer.origin().progress == next);
    CHECK(trainer.sampler() == baseline.sampler());
    same_model_and_optimizer(trainer,baseline);
}

}  // namespace
}  // namespace xiaqi
