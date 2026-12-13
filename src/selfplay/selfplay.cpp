#include "selfplay/selfplay.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <chrono>

namespace xiaqi {
namespace {

std::vector<SearchPrediction> predictions(const ModelOutput& out, torch::Tensor* raw = nullptr) {
    // 单盘完整前缀和多盘已选好的末位均取最后一列，整批先验与胜负一次传回 CPU。
    auto logits = out.logits.select(1, -1);
    auto priors = logits.softmax(-1);
    auto values = out.v.narrow(1, out.v.size(1)-1, 1);
    // 只在含抽样盘的真实根批附加 logits，避免逐盘同步 GPU。
    auto packed = (raw ? torch::cat({priors, values, logits}, 1)
                       : torch::cat({priors, values}, 1)).cpu().contiguous();
    if (raw) *raw = packed.narrow(1,kActionCount+1,kActionCount);
    auto data = packed.const_data_ptr<float>();
    std::vector<SearchPrediction> result(packed.size(0));
    for (auto& row : result) {
        std::copy_n(data, kActionCount, row.priors.begin());
        row.value = data[kActionCount];
        data += packed.size(1);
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

SelfPlay::Game::Game(GoEnv start, uint64_t id, uint64_t seed, ResignOptions resign)
    : env(std::move(start)), id(id), budget_rng(seed), move_rng(seed ^ 0xb1243ef7ULL),
      noise_seeds(seed ^ 0xc45aa618ULL), resignation(resign,noise_seeds) {}

void SelfPlayOptions::validate() const {
    search.validate();
    resignation.validate();
    encoder_cache.validate();
    if (parallel_games < 1 || inference_batch_size < 1) throw std::invalid_argument("invalid self-play batch size");
    GoEnv{rules};
}

SelfPlay::SelfPlay(MuZeroModel& model, SelfPlayOptions options, int games, int64_t step,
                   uint64_t first_id, std::mt19937_64& seeds, std::vector<GoEnv> probe_roots)
    : options_(options), requested_(games), step_(step), first_id_(first_id), seeds_(seeds),
      inference_(model,kBoardSize,std::min(options.parallel_games,games),options.search.maximum_budget(),
                 options.search.segment_length ? options.search.segment_length : options.search.max_depth,
                 options.use_kv_cache,options.search.segment_length > 0,options.profile),
      cache_(inference_,model.device(),std::min(options.parallel_games,games),options.encoder_cache),
      games_(std::min(options.parallel_games,games)), probe_roots_(std::move(probe_roots)),
      backup_depths_(SearchLimits{options.search.maximum_budget(),options.search.max_depth}.depth_bins()) {
    options_.validate();
    auto& indices = options_.review_games;
    std::ranges::sort(indices);
    if (indices.size() > size_t(games) || (!options_.partial_round && indices.size() == size_t(games)) || (!indices.empty() && (indices.front()<0 || indices.back()>=games))
        || std::ranges::adjacent_find(indices) != indices.end())
        throw std::invalid_argument("invalid review game indices");
    if (options_.trial_resign) report_.emplace();
    if (!probe_roots_.empty() && (probe_roots_.size() != size_t(games) ||
        std::ranges::any_of(probe_roots_, [](const GoEnv& env) {return env.result().has_value();})))
        throw std::invalid_argument("expected one nonterminal probe root per game");
}

std::vector<uint64_t> SelfPlay::active_ids() const {
    std::vector<uint64_t> ids;
    for (const auto& g : games_) if (g) ids.push_back(g->id);
    return ids;
}

EncoderCacheStats SelfPlay::encoder_stats() const {
    if (options_.search.segment_length) return cache_.stats();
    const auto& forwards = inference_.stats();
    const auto bytes = inference_.real_memory_bytes();
    return {.limit=bytes, .live=bytes, .peak=bytes,
            .requests=forwards.encoder.samples + forwards.prefix_decoder.samples, .hits=forwards.prefix_decoder.samples};
}

void SelfPlay::select_or_play(int slot, const OnFinishedGame& on_game) {
    auto& g = *games_[slot];
    while ((g.pending = g.tree->next_leaf())) {
        g.nodes = g.tree->pending_nodes(g.pending);
        if (!options_.search.segment_length) return;
        g.leaf = replay_search_leaf(g.env,*g.pending,options_.search.max_depth,options_.search.segment_length,
                                    options_.profile ? &rule_timing_ : nullptr);
        if (!g.leaf.terminal_value) return;
        g.tree->complete_terminal(g.pending,*g.leaf.terminal_value);
    }
    auto depths = g.tree->backup_depths();
    for (size_t d = 1; d < depths.size(); ++d) backup_depths_[d] += depths[d];
    const auto player = g.env.to_play();
    const double mean = g.tree->search_value();
    if (report_) g.trials.observe(player,mean,g.env.move_count()+1,options_.resignation.turns);
    if (g.review) {
        auto now = std::chrono::system_clock::now().time_since_epoch();
        g.review->turns.push_back({std::chrono::duration_cast<std::chrono::milliseconds>(now).count(),
                                   g.tree->root_value(),mean,g.tree->completed_simulations()});
    }
    if (g.resignation.observe(player,mean)) {
        g.env.resign();
    } else {
        auto move = finish_search_move(g.env,*g.tree,options_.search.temperature,g.move_rng);
        if (g.review) {
            const auto id = move.move.action;
            const auto& p = g.review->policy;
            g.review->turns.back().action = ActionReview{g.tree->visited_action(id), p.model[id],
                g.review->logits[id], p.noise ? std::optional((*p.noise)[id]) : std::nullopt};
        }
        simulations_ += move.budget;
        if (options_.search.budget_mode == SearchBudgetMode::Mixed) {
            if (move.budget == options_.search.slow_budget) ++g.slow;
            else ++g.fast;
        }
        g.moves.push_back(std::move(move.move));
    }
    inference_.release(g.root);
    g.tree.reset();
    g.anchors.clear();
    cache_.end_move(slot);
    if (!probe_roots_.empty()) {
        cache_.end_game(slot);
        games_[slot].reset();
        ++completed_;
    } else if (auto result = g.env.result()) {
        GameRecord record{.model_step=step_, .rules=options_.rules, .move_count=g.env.move_count(),
                          .black_result=result->black_result, .end_reason=result->reason,
                          .record_text=serialize_record_text(g.moves)};
        FinishedGame finished{.local_id=g.id, .record=std::move(record), .fast_moves=g.fast,
                              .slow_moves=g.slow, .encoder_trace=cache_.end_game(slot)};
        if (report_) {
            report_->natural.add(g.trials,*result,g.env.move_count());
            if (g.resignation.exempt()) report_->exempt.add(g.trials,*result,g.env.move_count());
        }
        if (g.review) {
            finished.review = GameReview{int(g.id-first_id_),std::move(g.review->turns),
                report_ ? std::optional(g.trials) : std::nullopt, g.resignation.exempt()};
        }
        ++completed_;
        games_[slot].reset();
        on_game(std::move(finished));
    }
}

void SelfPlay::roots(std::span<const int> slots, const OnFinishedGame& on_game) {
    std::vector<torch::Tensor> observations;
    std::vector<Anchor> anchors;
    for (int s : slots) {
        auto& g = *games_[s];
        auto obs = root_observation(g.env);
        if (options_.search.segment_length) {
            auto anchor = std::make_shared<EncoderInput>(obs);
            g.anchors.emplace(0,anchor);
            anchors.push_back(std::move(anchor));
        } else observations.push_back(std::move(obs));
    }
    auto roots = anchors.empty() ? inference_.prepare(slots,torch::stack(observations)) :
                                 inference_.prepare_encoded(slots,cache_.resolve(slots,anchors,true,true));
    torch::Tensor logits;
    bool capture = std::ranges::any_of(slots,[&](int s) { return bool(games_[s]->review); });
    auto rows = predictions(roots.predictions,capture ? &logits : nullptr);
    for (size_t b = 0; b < slots.size(); ++b) {
        auto& g = *games_[slots[b]];
        const auto limits = draw_search_limits(options_.search,g.budget_rng);
        g.root = roots.handles[b];
        g.tree = std::make_unique<SearchTree>(g.env.legal_actions(),rows[b],limits);
        std::mt19937_64 noise(g.noise_seeds());
        if (g.review)
            std::copy_n(logits[b].const_data_ptr<float>(), kActionCount, g.review->logits.begin());
        g.tree->mix_root_noise(options_.search.noise_fraction,options_.search.noise_concentration,noise,
                               g.review ? &g.review->policy : nullptr);
        select_or_play(slots[b],on_game);
    }
}

void SelfPlay::leaves(std::span<const int> slots, const OnFinishedGame& on_game) {
    std::vector<BranchInput> inputs;
    std::vector<Anchor> anchors;
    bool real_anchor = true;
    for (int s : slots) {
        auto& g = *games_[s];
        const auto offset = options_.search.segment_length ? g.leaf.anchor_depth : 0;
        auto actions = std::span<const ActionId>(*g.pending).subspan(offset);
        auto parents = std::span<const int64_t>(g.nodes.ancestors).subspan(offset);
        inputs.push_back({g.root,actions,parents,g.nodes.child});
        if (options_.search.segment_length) {
            if (g.leaf.observation.defined())
                g.anchors.emplace(g.nodes.child,std::make_shared<EncoderInput>(g.leaf.observation));
            anchors.push_back(g.anchors.at(actions.empty() ? g.nodes.child : parents.front()));
            real_anchor = offset == 0;
        }
    }
    auto rows = predictions(anchors.empty() ? inference_.evaluate(inputs) :
        inference_.evaluate_segment(inputs,cache_.resolve(slots,anchors,real_anchor,false)));
    for (size_t b = 0; b < slots.size(); ++b) {
        auto& g = *games_[slots[b]];
        if (options_.search.segment_length) g.tree->complete_leaf(g.pending,rows[b],g.leaf.legal);
        else g.tree->complete_leaf(g.pending,rows[b]);
        select_or_play(slots[b],on_game);
    }
}

void SelfPlay::advance(const OnFinishedGame& on_game) {
    c10::InferenceMode guard;
    enum Kind { RealRoot, RealPrefix, SegmentRoot, SegmentPrefix, Kinds };
    std::array<std::vector<int>,Kinds> batches;
    for (int s = 0; s < static_cast<int>(games_.size()); ++s) {
        auto& g = games_[s];
        if (!g && started_ < requested_) {
            GoEnv start = probe_roots_.empty() ? GoEnv(options_.rules) : probe_roots_.at(started_);
            g.emplace(std::move(start),first_id_+started_,seeds_(),options_.resignation);
            if (std::ranges::binary_search(options_.review_games,started_))
                g->review = std::make_unique<Game::Review>();
            ++started_;
        }
        if (!g) continue;
        Kind kind = RealRoot;
        if (g->tree) {
            kind = RealPrefix;
            if (g->leaf.anchor_depth)
                kind = g->leaf.observation.defined() ? SegmentRoot : SegmentPrefix;
        }
        batches[kind].push_back(s);
    }
    for (size_t kind = 0; kind < batches.size(); ++kind) {
        auto pending = std::span<const int>(batches[kind]);
        while (!pending.empty()) {
            auto batch = pending.first(std::min<size_t>(pending.size(),options_.inference_batch_size));
            if (kind == RealRoot) roots(batch,on_game);
            else leaves(batch,on_game);
            pending = pending.subspan(batch.size());
        }
    }
}
}  // namespace xiaqi
