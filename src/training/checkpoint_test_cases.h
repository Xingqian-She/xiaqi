#pragma once

#include "checkpoint/test_directory.h"
#include "training/training_test_data.h"
#include <c10/core/InferenceMode.h>

namespace xiaqi::training_test {

inline ModelOutput infer(Trainer& trainer, const TrainingBatch& batch) {
    c10::InferenceMode guard;
    auto& model = trainer.model();
    model.eval();
    auto dev = model.device();
    return model.forward(batch.root_observation.to(dev),batch.actions.to(dev),batch.action_lengths.to(dev));
}

inline void same_predictions(const ModelOutput& a, const ModelOutput& b) {
    same_tensor(a.logits,b.logits);
    same_tensor(a.v,b.v);
}

// 同一个已采批次供四条路径共同使用，连续训练基线直接保留设备上的活优化器。
inline void check_recovery_paths(torch::Device device) {
    test_checkpoint::Directory directory;
    auto mixed = example_batch(), fast = example_batch(false);
    AdamWSettings options{.warmup_steps=30};
    auto baseline = fresh(device,41,options), staged = fresh(device,41,options);
    auto disk = fresh(device,41,options), resumed = fresh(device,19);
    for (auto* trainer : {&baseline,&staged,&disk}) {
        trainer->train_step(mixed,2);
        trainer->train_step(fast,2);
    }
    auto history = baseline.optimizer_snapshot();
    REQUIRE(history.moments.at("policy.point.weight").step == 1);
    REQUIRE(history.moments.at("policy.pass.weight").step == 1);
    REQUIRE(history.moments.at("dynamics.input.identities").step == 2);
    REQUIRE(history.moments.at("value.first.weight").step == 2);
    auto expected = infer(baseline,mixed);
    staged.stage_optimizer_cpu();
    staged.stage_optimizer_cpu();
    REQUIRE(staged.optimizer_location() == OptimizerLocation::Cpu);
    REQUIRE(staged.model().device().type() == device.type());
    same_history(history,staged.optimizer_snapshot());
    same_predictions(expected,infer(staged,mixed));
    auto saved = staged.save_checkpoint(directory.path / "staged.pt");
    REQUIRE(staged.optimizer_location() == OptimizerLocation::Cpu);
    REQUIRE(resumed.load_checkpoint(saved.path) == saved);
    auto unloaded = disk.unload_optimizer_to_disk(directory.path / "disk.pt");
    REQUIRE(unloaded);
    disk.stage_optimizer_cpu();
    REQUIRE(disk.optimizer_location() == OptimizerLocation::Disk);
    REQUIRE(disk.unload_optimizer_to_disk(unloaded->path) == unloaded);
    same_predictions(expected,infer(disk,mixed));
    same_predictions(expected,infer(resumed,mixed));
    auto result = baseline.train_step(mixed,2);
    REQUIRE(result.model_step == 3);
    CHECK(result.learning_rate == options.learning_rate(3));
    for (auto* other : {&staged,&disk,&resumed}) {
        same_metrics(result,other->train_step(mixed,2));
        same_model_and_optimizer(baseline,*other);
        CHECK(other->optimizer_location() == OptimizerLocation::Device);
        for (auto& p : other->model().parameters()) {
            REQUIRE(p.device().type() == device.type());
            REQUIRE(p.grad().defined());
            REQUIRE(p.grad().device() == p.device());
        }
    }
}

}  // namespace xiaqi::training_test
