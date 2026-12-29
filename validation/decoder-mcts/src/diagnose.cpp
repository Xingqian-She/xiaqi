#include "search.h"

#include "go_observation/root_observation.h"
#include "training_window/training_window.h"
#include <c10/core/InferenceMode.h>
#include <cmath>

namespace validation {
namespace {
// 同一根只编码一次。第 i 行起点 t 的第 d 列对应目标 j=t+d，未走的填充列永远不读取。
torch::Tensor predict(PolicyValueModel& model, const std::vector<torch::Tensor>& obs,
                      const std::vector<int>& actions, const std::vector<int>& starts, int depth) {
    auto device = model.device();
    std::vector<torch::Tensor> blocks;
    for (size_t b = 0; b < starts.size(); b += 32) {
        auto n = int64_t(std::min<size_t>(32, starts.size() - b));
        auto ids = torch::zeros({n, depth}, torch::kInt64);
        auto lengths = torch::zeros({n}, torch::kInt64);
        std::vector<torch::Tensor> roots;
        for (int i = 0; i < n; ++i) {
            int t = starts[b+i];
            roots.push_back(obs[t]);
            int k = std::min(depth, int(actions.size()) - t);
            lengths.data_ptr<int64_t>()[i] = k;
            if (k) std::copy_n(actions.begin() + t, k, ids.data_ptr<int64_t>() + i*depth);
        }
        auto output = model.forward(torch::stack(roots).to(device), ids.to(device), lengths.to(device));
        blocks.push_back(torch::cat({output.logits.log_softmax(-1), output.v.unsqueeze(-1)}, 2).cpu());
    }
    return torch::cat(blocks).contiguous();
}

Json label(const ReplayedGame& game, int t, int threshold, const torch::Tensor& expected, int z) {
    auto window = make_training_window(game, t, 0, {.min_policy_visits=threshold});
    if (!torch::equal(expected, window.root_observation) || window.value_target.item<float>() != z)
        throw std::logic_error("window observation or perspective mismatch");
    const auto& votes = game.moves()[t].visits;
    int64_t n = 0;
    for (auto [a,count] : votes) n += count;
    bool keep = n >= threshold;
    if (window.policy_mask.item<bool>() != keep) throw std::logic_error("window mask mismatch");
    auto result = Json::array();
    if (keep) {
        std::vector<double> target(kBoard9.action_count());
        for (auto [a,count] : votes) {
            result.push_back({a,count});
            target[a] = double(count)/n;
        }
        auto p = window.policy_target.const_data_ptr<float>();
        for (int a = 0; a < kBoard9.action_count(); ++a)
            if (std::abs(target[a]-p[a]) > 1e-6) throw std::logic_error("window policy mismatch");
    }
    return result;
}
}  // namespace

Json diagnose(const engine::Settings& settings, const Json& request, std::vector<PolicyValueModel*> models) {
    c10::InferenceMode guard;
    const auto& config = settings.selfplay_for(kBoard9);
    const auto& source = request.at("game");
    const bool old = request.at("old").get<bool>();
    if (models.size() != size_t(old ? 2 : 1)) throw std::invalid_argument("diagnostic weights");
    const int depth = old ? 0 : 5;
    std::optional<ReplayedGame> history;
    std::vector<int> actions;
    if (source.contains("record_text")) {
        history = replay_game(engine::game_from_row(source));
        for (auto& move : history->moves()) actions.push_back(move.action);
    } else {
        if (old) throw std::invalid_argument("missing historical game");
        actions = source.at("actions").get<std::vector<int>>();
    }
    const auto final = replay(config.rules, actions).result().value();
    if (source.at("black_result") != final.black_result)
        throw std::invalid_argument("diagnostic game result mismatch");
    GoEnv env(config.rules);
    auto rows = Json::array();
    std::vector<torch::Tensor> obs;
    std::vector<int> starts;
    for (int j = 0; j < int(actions.size()); ++j) {
        obs.push_back(root_observation(env));
        int z = final.outcome_for(env.to_play());
        auto votes = history ? label(*history, j, config.search.slow_budget, obs.back(), z) : Json::array();
        if (!old || !votes.empty()) {
            starts.push_back(j);
            if (j >= depth)
                rows.push_back({{"ply",j}, {"action",actions[j]}, {"z",z}, {"legal",env.legal_actions()},
                                {"label",votes}, {"predictions",Json::array()}});
        }
        if (!env.play(actions[j])) throw std::logic_error("invalid diagnostic trajectory");
    }
    if (rows.empty()) return rows;
    for (auto model : models) {
        auto all = predict(*model, obs, actions, starts, depth);
        for (size_t i = 0; i < rows.size(); ++i) {
            for (int d = 0; d <= depth; ++d) {
                auto output = all[old ? i : i+depth-d][d];
                auto p = output.const_data_ptr<float>();
                auto n = kBoard9.action_count();
                if (!std::all_of(p,p+n+1,[](float x){ return std::isfinite(x); }))
                    throw std::runtime_error("non-finite prediction");
                rows[i]["predictions"].push_back({{"depth",d}, {"log_p",std::vector<float>(p,p+n)}, {"v",p[n]}});
            }
        }
    }
    return rows;
}
}  // namespace validation
