#include "replay_buffer/replay_buffer.h"
#include <array>
#include <iostream>

int main() {
    xiaqi::ReplayBuffer pool(xiaqi::kBoard9, {.target_windows = 8, .min_train_windows = 2});
    const std::array records{xiaqi::GameRecord{
        .game_id = 7, .rules = {xiaqi::kBoard9}, .move_count = 4,
        .black_result = -1, .record_text = "19 19:100\n29 29:100\n81 81:100\n81"}};  // B3 C4 pass pass
    const auto imported = pool.add_games(records);
    if (!imported.rejected.empty() || !imported.status.ready) {
        return 1;
    }
    std::mt19937_64 rng(42);
    const auto batch = pool.sample_batch(4, 3, rng, {.augment_symmetries = true});
    std::cout << imported.status.window_count << ' ' << batch.actions.size(0) << ' '
              << batch.actions.size(1) << '\n';
    // 看清 B3 的八个像。pass 在每个变换下都留在最后。
    const auto size = xiaqi::kBoard9;
    auto b3 = size.parse_gtp_vertex("B3").value();
    for (auto symmetry : xiaqi::kBoardSymmetries) {
        auto perm = size.action_permutation(symmetry);
        std::cout << "B3 -> " << *size.format_gtp_vertex(perm[b3]) << "  pass=" << perm[size.pass()] << '\n';
    }
    const auto original = xiaqi::parse_record_text(size, records.front().record_text);
    for (size_t row = 0; row < batch.starts.size(); ++row) {
        auto t = batch.starts[row].t;
        std::cout << "start=" << t << "  symmetry=" << int(batch.symmetries[row]);
        if (batch.actions.size(1) > 0) {
            auto first = batch.actions[row][0].item<int>();
            std::cout << "  " << *size.format_gtp_vertex(original.at(t).action)
                      << " -> " << *size.format_gtp_vertex(first);
        }
        std::cout << '\n';
    }
}
