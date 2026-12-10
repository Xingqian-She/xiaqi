#include "selfplay/selfplay.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>

namespace xiaqi {
namespace {

std::vector<SearchPrediction> predictions(const ModelOutput& out) {
    // 单盘完整前缀和多盘已选好的末位均取最后一列，整批先验与胜负一次传回 CPU。
    auto priors = out.logits.select(1, -1).softmax(-1);
    auto values = out.v.narrow(1, out.v.size(1)-1, 1);
    auto packed = torch::cat({priors, values}, 1).cpu().contiguous();
    auto data = packed.const_data_ptr<float>();
    std::vector<SearchPrediction> result(packed.size(0));
    for (auto& row : result) {
        std::copy_n(data, kActionCount, row.priors.begin());
        row.value = data[kActionCount];
        data += kActionCount+1;
    }
    return result;
}
}  // namespace

RootEvaluator model_root_evaluator(MuZeroModel& model) {
    return [&model](const torch::Tensor& obs) {
        c10::InferenceMode guard;
        model.eval();
        auto root = model.prepare_root(model.encode(obs.unsqueeze(0).to(model.device())));
        auto evaluate = [&model,root](std::span<const ActionId> prefix) {
            c10::InferenceMode guard;
            auto opts = torch::TensorOptions().dtype(torch::kInt64).device(model.device());
            auto actions = torch::tensor(std::vector<int64_t>(prefix.begin(), prefix.end()), torch::kInt64).to(model.device());
            auto out = model.decode(root, actions.unsqueeze(0), torch::full({1}, actions.numel(), opts));
            return predictions(out).front();
        };
        return RootEvaluation{evaluate({}), evaluate};
    };
}

void SelfPlayOptions::validate() const {
    search.validate();
    if (parallel_games < 1) throw std::invalid_argument("parallel_games must be positive");
    GoEnv{rules};
}

SelfPlay::SelfPlay(MuZeroModel& model, SelfPlayOptions options, int games, int64_t step,
                   uint64_t first_id, std::mt19937_64& seeds)
    : options_(options), requested_(games), step_(step), first_id_(first_id), seeds_(seeds),
      inference_(model,kBoardSize,std::min(options.parallel_games,games),options.search.maximum_budget(),
                 options.search.max_depth,options.use_kv_cache),
      games_(std::min(options.parallel_games,games)) {
    options_.validate();
}

std::vector<uint64_t> SelfPlay::active_ids() const {
    std::vector<uint64_t> ids;
    for (const auto& g : games_) if (g) ids.push_back(g->id);
    return ids;
}

void SelfPlay::select_or_play(int slot, const OnFinishedGame& on_game) {
    auto& g = *games_[slot];
    g.pending = g.tree->next_leaf();
    if (g.pending) return;
    auto move = finish_search_move(g.env,*g.tree,options_.search.temperature,g.move_rng);
    g.rng = g.move_rng;
    simulations_ += move.budget;
    if (options_.search.budget_mode == SearchBudgetMode::Mixed) {
        if (move.budget == options_.search.slow_budget) ++g.slow;
        else ++g.fast;
    }
    g.moves.push_back(std::move(move.move));
    inference_.release(g.root);
    g.tree.reset();
    if (auto result = g.env.result()) {
        GameRecord record{.model_step=step_, .rules=options_.rules, .move_count=g.env.move_count(),
                          .black_result=result->black_result, .end_reason=result->reason,
                          .record_text=serialize_record_text(g.moves)};
        FinishedGame finished{g.id,std::move(record),g.fast,g.slow};
        ++completed_;
        games_[slot].reset();
        on_game(std::move(finished));
    }
}

void SelfPlay::advance(const OnFinishedGame& on_game) {
    c10::InferenceMode guard;
    std::vector<int> slots;
    std::vector<torch::Tensor> observations;
    for (int s = 0; s < static_cast<int>(games_.size()); ++s) {
        auto& g = games_[s];
        if (!g && started_ < requested_) {
            g.emplace(options_.rules,first_id_+started_,seeds_());
            ++started_;
        }
        if (g && !g->tree) {
            slots.push_back(s);
            observations.push_back(root_observation(g->env));
        }
    }
    if (!slots.empty()) {
        auto roots = inference_.prepare(slots,torch::stack(observations));
        auto rows = predictions(roots.predictions);
        for (size_t b = 0; b < slots.size(); ++b) {
            auto& g = *games_[slots[b]];
            g.move_rng = g.rng;
            auto limits = draw_search_limits(options_.search,g.move_rng);
            g.root = roots.handles[b];
            g.tree = std::make_unique<SearchTree>(g.env.legal_actions(),rows[b],limits);
            select_or_play(slots[b],on_game);
        }
        return;
    }

    std::vector<LeafNodes> paths;
    std::vector<BranchInput> leaves;
    paths.reserve(games_.size());
    for (int s = 0; s < static_cast<int>(games_.size()); ++s) {
        if (!games_[s]) continue;
        auto& g = *games_[s];
        paths.push_back(g.tree->pending_nodes(g.pending));
        leaves.push_back({g.root,*g.pending,paths.back().ancestors,paths.back().child});
        slots.push_back(s);
    }
    if (slots.empty()) return;
    auto rows = predictions(inference_.evaluate(leaves));
    for (size_t b = 0; b < slots.size(); ++b) {
        auto& g = *games_[slots[b]];
        g.tree->complete_leaf(g.pending,rows[b]);
        select_or_play(slots[b],on_game);
    }
}

}  // namespace xiaqi
