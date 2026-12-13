#include "engine/protocol.h"
#include "training_window/training_window.h"
#include <c10/core/InferenceMode.h>
#include <cmath>

namespace xiaqi::engine {

Json score_probe(MuZeroModel& model, const GameRecord& record, int64_t batch_size) {
    if (batch_size < 1) throw std::invalid_argument("invalid probe batch size");
    auto game = replay_game(record);
    c10::InferenceMode guard;
    model.eval();
    Json rows = Json::array();
    for (int64_t first = 0; first < record.move_count; first += batch_size) {
        const auto n = std::min<int64_t>(batch_size,record.move_count-first);
        std::vector<torch::Tensor> boards, scores, offsets;
        for (int64_t i = 0; i < n; ++i) {
            auto w = make_training_window(game,first+i,0);
            boards.push_back(w.root_observation);
            scores.push_back(w.score_target);
            offsets.push_back(w.score_offset);
            rows.push_back({{"ply",first+i},{"target",w.value_target.item<float>()}});
        }
        auto ids = torch::TensorOptions().device(model.device()).dtype(torch::kInt64);
        auto out = model.forward(torch::stack(boards).to(model.device()),torch::empty({n,0},ids),torch::zeros({n},ids));
        auto value = out.v.cpu();
        for (int64_t i = 0; i < n; ++i) rows[first+i]["v"] = value[i].item<float>();
        if (!game.result().black_margin) continue;

        auto points = torch::cat(scores), offset = torch::cat(offsets);
        auto logits = model.score_logits(out.hidden,kBoardSize).squeeze(1).cpu();
        auto dist = score_distribution(logits,points,offset);
        auto mean = out.score_mean.cpu(), stdev = out.score_stdev.cpu();
        auto probabilities = dist.probability.accessor<float,2>();
        for (int64_t i = 0; i < n; ++i) {
            const double mu = mean[i].item<float>(), sd = stdev[i].item<float>();
            const double bm = dist.mean[i].item<double>(), bs = dist.stdev[i].item<float>();
            const double c = score_center(mu,kBoardSize), d = offset[i].item<double>();
            double exact = 0, win = 0, cumulative = 0, lo = -kBoardPoints+d, hi = lo;
            for (int j = 0; j <= 2*kBoardPoints; ++j) {
                const double p = probabilities[i][j], s = j-kBoardPoints+d;
                if (cumulative < .05) lo = s;
                if (cumulative < .95) hi = s;
                cumulative += p;
                exact += p*expected_score_utility(s,0,c,kBoardSize);
                win += p*(s > 0 ? 1. : s == 0 ? .5 : 0.);
            }
            if (!std::isfinite(cumulative) || std::abs(1.-cumulative) > 1e-4)
                throw std::runtime_error("invalid score belief");
            rows[first+i].update({{"points",points[i].item<double>()},{"mean",mu},{"stdev",sd},
                {"belief_mean",bm},{"belief_stdev",bs},{"belief_win",win},{"lo",lo},{"hi",hi},
                {"nll",dist.nll[i].item<double>()},{"cdf",dist.cdf_loss[i].item<double>()},
                {"exact",exact},{"gaussian",expected_score_utility(bm,bs,c,kBoardSize)},
                {"predicted",expected_score_utility(mu,sd,c,kBoardSize)}});
        }
    }
    return rows;
}

}  // namespace xiaqi::engine
