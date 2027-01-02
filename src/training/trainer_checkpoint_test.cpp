#include "training/checkpoint_test_cases.h"
#include <catch2/matchers/catch_matchers.hpp>
#include <csignal>
#include <sys/resource.h>

namespace xiaqi {
namespace {
using namespace training_test;

TEST_CASE("sampling and symmetry resume at the next draw across warmup and staging") {
    test_checkpoint::Directory directory;
    auto pool = example_pool();
    AdamWSettings options{.warmup_steps=3};
    auto a = fresh(torch::kCPU,41,options), b = fresh(torch::kCPU,41,options);
    const StepOptions spec{3,2,1,600};
    for (int t=1; t<=5; ++t) {
        auto left = a.sampler(), right = b.sampler();
        auto l = pool.sample_batch(3,2,left,{true,600});
        auto r = pool.sample_batch(3,2,right,{true,600});
        CHECK((l.starts == r.starts));
        CHECK((l.symmetries == r.symmetries));
        CHECK(torch::equal(l.root_observation,r.root_observation));
        CHECK(torch::equal(l.actions,r.actions));
        CHECK(torch::equal(l.policy_target,r.policy_target));
        auto expected = a.sample_and_train(pool,spec);
        auto actual = b.sample_and_train(pool,spec,TrainingProgress{7,t/2});
        CHECK(a.sampler() == left);
        CHECK(b.sampler() == left);
        same_metrics(expected,actual);
        same_model_and_optimizer(a,b);
        if (t == 2) b.stage_optimizer_cpu();
        auto saved = b.save_checkpoint(directory.path/"resume.pt");
        if (t == 2) {
            // 已训练的 origin 含非零计划步。须从完整文件恢复进度，避免用新权重冒充旧进度。
            CHECK_THROWS_AS(Trainer(b.model().config(), torch::kCPU, options, 41, b.origin()), std::invalid_argument);
        }
        auto reopened = fresh(torch::kCPU,99);
        reopened.load_checkpoint(saved.path);
        CHECK(reopened.origin().progress.plan_steps == t/2);
        b = std::move(reopened);
    }
}

TEST_CASE("failure during AdamW never publishes a damaged update") {
    test_checkpoint::Directory directory;
    auto trainer = fresh(torch::kCPU,41,{.lr=1e100});
    auto saved = trainer.save_checkpoint(directory.path / "good.pt");
    auto pool = example_pool();
    CHECK_THROWS(trainer.sample_and_train(pool,{4,2,2,600}));
    REQUIRE(trainer.optimizer_location() == OptimizerLocation::FailedUpdate);
    CHECK(trainer.model_step() == 0);
    CHECK_THROWS(trainer.model());
    CHECK_THROWS(trainer.save_checkpoint(saved.path));
    REQUIRE(trainer.load_checkpoint(saved.path) == saved);
    CHECK(trainer.optimizer_location() == OptimizerLocation::Fresh);
}

TEST_CASE("on CPU four recovery paths produce the same next AdamW update") {
    check_recovery_paths(torch::kCPU);
}

TEST_CASE("linear warmup resumes from completed updates and constant rate files retain their schedule") {
    test_checkpoint::Directory directory;
    AdamWSettings options{.warmup_steps=30};
    auto baseline = fresh(torch::kCPU,41,options), reader = fresh();
    auto batch = example_batch();
    for (int t = 1; t <= 31; ++t) {
        const double expected = options.lr * (std::min(t,30) / 30.);
        auto metrics = baseline.train_step(batch,2);
        CHECK(metrics.learning_rate == expected);
        if (t == 15) reader.load_checkpoint(baseline.save_checkpoint(directory.path / "ramp.pt").path);
        if (t > 15) same_metrics(metrics,reader.train_step(batch,2));
        auto history = baseline.optimizer_snapshot();
        for (const auto& group : history.groups) CHECK(group.actual_lr == expected);
    }
    same_model_and_optimizer(baseline,reader);
    auto legacy = fresh(torch::kCPU,42,{.lr=.001});
    legacy.train_step(batch,2);
    reader.load_checkpoint(legacy.save_checkpoint(directory.path / "constant.pt").path);
    CHECK(reader.train_step(batch,2).learning_rate == .001);
}

TEST_CASE("a fresh step zero and an inference-only step zero have distinct training rights") {
    test_checkpoint::Directory directory;
    auto path = directory.path / "zero.pt";
    auto baseline = fresh(), reader = fresh(torch::kCPU,81);
    auto batch = example_batch();
    baseline.stage_optimizer_cpu();
    REQUIRE_FALSE(baseline.unload_optimizer_to_disk(path));
    REQUIRE(baseline.optimizer_location() == OptimizerLocation::Fresh);
    CHECK_NOTHROW(baseline.require_training());
    baseline.save_checkpoint(path);
    reader.load_checkpoint(path,LoadMode::Weights);
    REQUIRE(reader.optimizer_location() == OptimizerLocation::WeightsOnly);
    CHECK(reader.model_step() == 0);
    CHECK_THROWS_AS(reader.require_training(), TrainingStateRequired);
    same_predictions(infer(baseline,batch),infer(reader,batch));
    CHECK_THROWS_WITH(reader.train_step(batch,2),"training_state_required");
    CHECK_THROWS_WITH(reader.save_checkpoint(path),"training_state_required");
    reader.load_checkpoint(path);
    CHECK(reader.optimizer_location() == OptimizerLocation::Fresh);
    CHECK_NOTHROW(reader.require_training());
    reader.train_step(batch,2);
    baseline.train_step(batch,2);
    same_model_and_optimizer(reader,baseline);
    auto trained = baseline.save_checkpoint(path);
    reader.load_checkpoint(path, LoadMode::Weights);
    CHECK(reader.model_step() == trained.model_step);
    same_predictions(infer(baseline,batch),infer(reader,batch));
    CHECK_THROWS_WITH(reader.train_step(batch,2),"training_state_required");
}

TEST_CASE("same step replacement cannot attach stale optimizer history but an explicit resume switches both") {
    test_checkpoint::Directory directory;
    auto path = directory.path / "shared.pt";
    auto a = fresh(), b = fresh(torch::kCPU, 75);
    auto batch = example_batch();
    a.train_step(batch,2);
    b.train_step(batch,2);
    auto before = infer(a,batch);
    REQUIRE_FALSE(torch::allclose(before.v, infer(b,batch).v));
    auto old = a.unload_optimizer_to_disk(path).value();
    auto replacement = b.save_checkpoint(path);
    REQUIRE(old.model_step == replacement.model_step);
    REQUIRE(old.snapshot_id != replacement.snapshot_id);
    CHECK_THROWS(a.train_step(batch,2));
    REQUIRE(a.optimizer_location() == OptimizerLocation::Disk);
    CHECK(a.model_step() == 1);
    same_predictions(before,infer(a,batch));
    a.load_checkpoint(path);
    a.train_step(batch,2);
    b.train_step(batch,2);
    same_model_and_optimizer(a,b);
}

TEST_CASE("root-only sparse history survives disk relocation and previously unused heads start at one") {
    test_checkpoint::Directory directory;
    auto trainer = fresh(), baseline = fresh();
    auto root = window_batch({.game_id=1, .rules = {kBoard9}, .move_count=1, .black_result=1,
                              .end_reason=EndReason::Resignation, .record_text="0"},0,0);
    trainer.train_step(root,1);
    baseline.train_step(root,1);
    auto first = trainer.unload_optimizer_to_disk(directory.path / "first.pt").value();
    auto copy = trainer.save_checkpoint(directory.path / "copy.pt");
    std::filesystem::remove(first.path);
    auto history = trainer.optimizer_snapshot();
    CHECK_FALSE(history.moments.contains("policy.point.weight"));
    CHECK_FALSE(history.moments.contains("policy.pass.weight"));
    CHECK_FALSE(history.moments.contains("dynamics.input.projection.weight"));
    CHECK(history.moments.at("value.first.weight").step == 1);
    auto next = example_batch();
    trainer.train_step(next,2);
    baseline.train_step(next,2);
    same_model_and_optimizer(trainer,baseline);
    CHECK(trainer.optimizer_snapshot().moments.at("policy.point.weight").step == 1);
    CHECK(trainer.last_checkpoint() == copy);
}

TEST_CASE("failed reads leave live weights and their attached optimizer usable") {
    test_checkpoint::Directory directory;
    auto a = fresh(), baseline = fresh();
    auto data = example_batch();
    a.train_step(data,2);
    baseline.train_step(data,2);
    auto path = directory.path / "broken.pt";
    baseline.save_checkpoint(path);
    std::filesystem::resize_file(path,600);
    for (auto mode : {LoadMode::Weights, LoadMode::Resume}) CHECK_THROWS(a.load_checkpoint(path,mode));
    same_model_and_optimizer(a,baseline);
    a.train_step(data,2);
    baseline.train_step(data,2);
    same_model_and_optimizer(a,baseline);
}

// 当前测试进程的临时文件真实地遇到 EFBIG，即使容器用户是 root 也可复核。
class SmallFileLimit {
public:
    SmallFileLimit() {
        if (::getrlimit(RLIMIT_FSIZE,&previous)) throw std::runtime_error("getrlimit failed");
        prior_signal = std::signal(SIGXFSZ,SIG_IGN);
        auto limit = previous;
        limit.rlim_cur = 1024;
        if (::setrlimit(RLIMIT_FSIZE,&limit)) {
            std::signal(SIGXFSZ,prior_signal);
            throw std::runtime_error("setrlimit failed");
        }
    }
    ~SmallFileLimit() {
        ::setrlimit(RLIMIT_FSIZE,&previous);
        std::signal(SIGXFSZ,prior_signal);
    }
private:
    struct rlimit previous{};
    using Signal = void (*)(int);
    Signal prior_signal{};
};

TEST_CASE("a partial temporary write preserves the old target and the next in-memory update") {
    test_checkpoint::Directory directory;
    auto path = directory.path / "latest.pt";
    auto a = fresh(), baseline = fresh(), reader = fresh();
    auto mixed = example_batch(), fast = example_batch(false);
    a.train_step(mixed,2);
    baseline.train_step(mixed,2);
    auto old = a.save_checkpoint(path);
    auto old_state = a.optimizer_snapshot();
    auto old_prediction = infer(a,mixed);
    a.train_step(fast,2);
    baseline.train_step(fast,2);
    auto location = OptimizerLocation::Device;
    SECTION("active device optimizer") {}
    SECTION("CPU-staged optimizer") {
        a.stage_optimizer_cpu();
        location = OptimizerLocation::Cpu;
    }
    std::optional<CheckpointInfo> reported;
    {
        SmallFileLimit limit;
        try {
            a.unload_optimizer_to_disk(path);
        } catch (const CheckpointSaveError& e) {
            reported = e.last_checkpoint;
        }
    }
    REQUIRE(reported == old);
    REQUIRE(a.last_checkpoint() == old);
    REQUIRE(a.optimizer_location() == location);
    REQUIRE(reader.load_checkpoint(path) == old);
    same_history(old_state, reader.optimizer_snapshot());
    same_predictions(old_prediction,infer(reader,mixed));
    CHECK(std::distance(std::filesystem::directory_iterator(directory.path), {}) == 1);
    same_metrics(a.train_step(mixed,2),baseline.train_step(mixed,2));
    same_model_and_optimizer(a,baseline);
}

}  // namespace
}  // namespace xiaqi
