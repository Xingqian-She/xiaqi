#include "model/examples/small.h"
#include "selfplay/selfplay.h"
#include <iostream>
#include <random>

int main() {
    using namespace xiaqi;
    torch::manual_seed(42);
    PolicyValueModel model(small_model);
    model.eval();
    std::mt19937_64 seeds(42);
    SelfPlayOptions options;
    options.rules = {.board_size = BoardSize{13}, .max_moves = 6};
    options.parallel_games = 2;
    options.batching.encoder_batch_size = 2;
    options.batching.decoder_batch_size = 1;
    options.search.fixed_budget = 8;

    constexpr int games = 3, model_step = 0, first_id = 1;
    SelfPlay task(model, options, games, model_step, first_id, seeds);
    int moves = 0;
    while (task.completed() < games) {
        task.advance([&](FinishedGame game) {
            moves += game.record.move_count;
            std::cout << "game " << game.local_id << '\n' << game.record.record_text << '\n';
        });
    }
    std::cout << "games=" << task.completed() << "  moves=" << moves
              << "  backups=" << task.simulations() << "  rounds=" << task.batching_stats().rounds << '\n';
}
