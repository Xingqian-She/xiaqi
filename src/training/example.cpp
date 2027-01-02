#include "training/trainer.h"
#include "model/examples/small.h"
#include <array>
#include <iostream>

int main() {
    using namespace xiaqi;
    ReplayBuffer pool(kBoard9, {.target_windows=8, .min_train_windows=2});
    pool.add_games(std::array{GameRecord{.game_id=1, .rules={kBoard9}, .move_count=2,
                                         .black_result=-1, .record_text="81 81:100\n81"}});
    std::mt19937_64 rng(42);
    auto batch = pool.sample_batch(2, 3, rng);
    torch::manual_seed(42);
    Trainer trainer(small_model);
    auto weight = trainer.model().named_parameters()["policy.pass.weight"];
    auto before = weight.detach().clone();

    // 只反向时可以读梯度。真实更新会重新计算该批梯度，再做一次全局裁剪和 AdamW。
    auto losses = backward_batch(trainer.model(), batch, 1);
    std::cout << "loss=" << losses.total_loss << "  pass gradient=" << weight.grad().norm().item<float>()
              << "  step=" << trainer.model_step() << '\n';
    auto updated = trainer.train_step(batch, 1);
    std::cout << "gradient norm=" << updated.gradient_norm
              << "  pass change=" << (weight.detach() - before).norm().item<float>()
              << "  step=" << trainer.model_step() << '\n';
}
