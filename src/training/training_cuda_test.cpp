#include "training/checkpoint_test_cases.h"
#include <torch/cuda.h>

namespace xiaqi {
namespace {
using namespace training_test;

TEST_CASE("real CUDA SDPA backward and staged disk and resumed AdamW agree on the next batch") {
    REQUIRE(torch::cuda::is_available());
    check_recovery_paths(torch::Device(torch::kCUDA,0));
}

TEST_CASE("restored AdamW slots bind to the original CUDA parameters including AMSGrad") {
    REQUIRE(torch::cuda::is_available());
    auto trainer = fresh(torch::Device(torch::kCUDA,0), 41, {.amsgrad = true});
    auto batch = example_batch();
    trainer.train_step(batch,2);
    REQUIRE(infer(trainer,batch).logits.is_cuda());
    trainer.stage_optimizer_cpu();
    auto snapshot = trainer.optimizer_snapshot();
    auto restored = restore_adamw(trainer.model(),snapshot,trainer.model_step());
    for (auto& p : trainer.model().named_parameters()) {
        auto& m = snapshot.moments.at(p.key());
        CHECK(m.first.is_cpu());
        CHECK(m.second.is_cpu());
        CHECK(m.max_second.is_cpu());
        auto& slot = static_cast<const torch::optim::AdamWParamState&>(*restored->state().at(p.value().unsafeGetTensorImpl()));
        CHECK(slot.exp_avg().device() == p.value().device());
        CHECK(slot.exp_avg_sq().device() == p.value().device());
        CHECK(slot.max_exp_avg_sq().device() == p.value().device());
    }
    CHECK_THROWS_AS(trainer.model().encode(batch.root_observation),std::invalid_argument);
}

}  // namespace
}  // namespace xiaqi
