#include "training/trainer.h"
#include "model/examples/small.h"
#include <array>
#include <iostream>

int main() {
    using namespace xiaqi;
    torch::manual_seed(42);
    Trainer trainer(small_model);
    ReplayBuffer pool(kBoard9, {.target_windows=8, .min_train_windows=2});
    pool.add_games(std::array{GameRecord{.game_id=1, .rules={kBoard9}, .move_count=2,
                                         .black_result=-1, .record_text="81 81:100\n81"}});
    StepOptions options{.batch_size=2, .unroll=3, .mini_batch_size=1};
    trainer.sample_and_train(pool, options, TrainingProgress{.game_id=1, .plan_steps=1});
    auto saved = trainer.save_checkpoint(std::filesystem::temp_directory_path() / (snapshot_token() + ".pt"));

    // 先匹配实验与配置，进度和权重版本由加载恢复。不能把非零计划步当成构造参数。
    ModelOrigin identity{.experiment=saved.origin.experiment, .config=saved.origin.config};
    Trainer reader(small_model, torch::kCPU, {}, 42, identity);
    reader.load_checkpoint(saved.path, LoadMode::Weights);
    std::cout << "weights step=" << reader.model_step()
              << "  weights only=" << (reader.optimizer_location() == OptimizerLocation::WeightsOnly) << '\n';
    reader.load_checkpoint(saved.path, LoadMode::Resume, saved.snapshot_id);
    reader.sample_and_train(pool, options, TrainingProgress{.game_id=1, .plan_steps=2});
    std::cout << "resumed step=" << reader.model_step()
              << "  plan=" << reader.origin().progress.plan_steps << '\n';
    std::filesystem::remove(saved.path);
}
