#include "engine/value_probe.h"
#include "training_window/training_window.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>

namespace xiaqi::engine {

Json value_probe(PolicyValueModel& model, const GameRecord& record, int64_t batch_size) {
    if (batch_size < 1) throw std::invalid_argument("invalid probe batch size");
    const auto game = replay_game(record);
    c10::InferenceMode guard;
    model.eval();
    auto ids = torch::TensorOptions().device(model.device()).dtype(torch::kInt64);
    Json rows = Json::array();
    for (int64_t first = 0; first < record.move_count; first += batch_size) {
        const auto n = std::min<int64_t>(batch_size, record.move_count - first);
        std::vector<torch::Tensor> boards;
        boards.reserve(n);
        for (int64_t i = 0; i < n; ++i) {
            const auto root = make_training_window(game, first + i, 0);
            boards.push_back(root.root_observation);
            rows.push_back({{"ply", first + i}, {"target", root.value_target.item<float>()}});
        }
        auto values = model.forward(torch::stack(boards).to(model.device()),
                                    torch::empty({n,0}, ids), torch::zeros({n}, ids)).v.cpu();
        for (int64_t i = 0; i < n; ++i) rows[first + i]["v"] = values[i].item<float>();
    }
    return rows;
}

}  // namespace xiaqi::engine
