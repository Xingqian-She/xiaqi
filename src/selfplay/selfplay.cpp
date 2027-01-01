#include "selfplay/selfplay.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <chrono>

namespace xiaqi {
namespace {

// 只在诊断时读时钟。计量边界由调用处明确，普通采棋不对显卡做额外同步。
template<class F>
void measure(bool profile, double& milliseconds, F&& run) {
    if (!profile) return run();
    const auto start = std::chrono::steady_clock::now();
    run();
    milliseconds += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

std::vector<SearchPrediction> predictions(const ModelOutput& out, BoardSize size, torch::Tensor* raw = nullptr) {
    // 两种推理都取最后一列，只在需要复盘时附带原始策略分数。整批一次传回 CPU。
    auto logits = out.logits.select(1, -1);
    const auto width = size.action_count();
    if (logits.size(1) != width) throw std::invalid_argument("policy width does not match board_size");
    auto value = out.v.select(1, -1).unsqueeze(1);
    std::vector<torch::Tensor> fields{logits.softmax(-1), value};
    if (raw) fields.push_back(logits);
    auto packed = torch::cat(fields,1).cpu().contiguous();
    if (raw) *raw = packed.narrow(1, width + 1, width);
    auto data = packed.const_data_ptr<float>();
    std::vector<SearchPrediction> result;
    result.reserve(packed.size(0));
    for (int64_t i = 0; i < packed.size(0); ++i) {
        auto& row = result.emplace_back(size, data[width]);
        std::copy_n(data, width, row.priors.begin());
        data += packed.size(1);
    }
    return result;
}
}  // namespace

RootEvaluator model_root_evaluator(PolicyValueModel& model) {
    return [&model](const torch::Tensor& obs) {
        const auto size = observation_board_size(obs);
        c10::InferenceMode guard;
        model.eval();
        auto root = model.encode(obs.unsqueeze(0).to(model.device()));
        auto evaluate = [&model,root,size](std::span<const ActionId> prefix) {
            c10::InferenceMode guard;
            auto opts = torch::TensorOptions().dtype(torch::kInt64).device(model.device());
            auto actions = torch::tensor(std::vector<int64_t>(prefix.begin(), prefix.end()), torch::kInt64).to(model.device());
            auto out = model.predict_leaf(root,actions.unsqueeze(0),torch::full({1},actions.numel(),opts));
            return predictions(out, size).front();
        };
        return RootEvaluation{evaluate({}), evaluate};
    };
}

SelfPlay::Game::Game(GoEnv start, uint64_t id, uint64_t seed, ResignOptions resign, std::optional<bool> eligible)
    : env(std::move(start)), id(id), budget_rng(seed), move_rng(seed ^ 0xb1243ef7ULL),
      noise_seeds(seed ^ 0xc45aa618ULL), resignation(resign,noise_seeds,eligible) {}

void SelfPlayOptions::validate() const {
    search.validate();
    resignation.validate();
    encoder_cache.validate();
    if (cuda_graphs && inference_cache == CacheMode::FullPrefix)
        throw std::invalid_argument("cuda_graphs requires inference_cache=root_projection or branch_a");
    if (parallel_games < 1) throw std::invalid_argument("parallel_games must be positive");
    batching.validate();
    GoEnv{rules,board_impl};
}

SelfPlay::SelfPlay(PolicyValueModel& model, SelfPlayOptions options, int games, int64_t step,
                   uint64_t first_id, std::mt19937_64& seeds, std::vector<GoEnv> probe_roots)
    : options_(options), requested_(games), step_(step), first_id_(first_id), seeds_(seeds),
      inference_(model,options.rules.board_size.side(),std::min(options.parallel_games,games),options.search.maximum_budget(),
                 options.search.segment_length,options.inference_cache,
                 {.profile=options.profile, .cuda_graphs=options.cuda_graphs,
                  .forward_reserve_bytes=options.encoder_cache.forward_reserve_bytes}),
      cache_(inference_,model.device(),std::min(options.parallel_games,games),options.encoder_cache),
      batches_(cache_,options.batching,options.profile),
      games_(std::min(options.parallel_games,games)), probe_roots_(std::move(probe_roots)),
      backup_depths_(SearchLimits{options.search.maximum_budget(),options.search.max_depth}.depth_bins()) {
    options_.validate();
    probe_backups_.resize(probe_roots_.size());
    if (auto& allowed = options_.resign_allowed) {
        std::ranges::sort(*allowed);
        if ((!allowed->empty() && (allowed->front() < 0 || allowed->back() >= games)) ||
            std::ranges::adjacent_find(*allowed) != allowed->end())
            throw std::invalid_argument("invalid resignation game indices");
    }
    auto& indices = options_.review_games;
    std::ranges::sort(indices);
    if (indices.size() > size_t(games) || (!options_.partial_round && indices.size() == size_t(games)) || (!indices.empty() && (indices.front()<0 || indices.back()>=games))
        || std::ranges::adjacent_find(indices) != indices.end())
        throw std::invalid_argument("invalid review game indices");
    if (options_.trial_resign) report_.emplace();
    if (!probe_roots_.empty() && (probe_roots_.size() != size_t(games) ||
        std::ranges::any_of(probe_roots_, [&](const GoEnv& env) {
            return env.board_size() != options.rules.board_size || env.implementation() != options.board_impl || env.result().has_value();
        })))
        throw std::invalid_argument("expected one nonterminal probe root per game matching board_size and board_impl");
}

std::vector<uint64_t> SelfPlay::active_ids() const {
    std::vector<uint64_t> ids;
    for (const auto& g : games_) if (g) ids.push_back(g->id);
    return ids;
}

EncoderCacheStats SelfPlay::encoder_stats() const {
    return cache_.stats();
}

void SelfPlay::select_or_play(int slot, const OnFinishedGame& on_game) {
    auto& g = *games_[slot];
    for (;;) {
        measure(options_.profile,timing_.select_ms,[&] {
            g.pending = g.tree->next_leaf();
            if (g.pending) g.nodes = g.tree->pending_nodes(g.pending);
        });
        if (!g.pending) break;
        measure(options_.profile,timing_.replay_ms,[&] {
            g.leaf = g.replay.evaluate(g.env,*g.pending,options_.search.max_depth,options_.search.segment_length,
                                       options_.profile ? &timing_.rules : nullptr);
        });
        if (!g.leaf.terminal_value) return;
        measure(options_.profile,timing_.complete_ms,[&] {
            g.tree->complete_terminal(g.pending,*g.leaf.terminal_value);
        });
    }
    auto depths = g.tree->backup_depths();
    for (size_t d = 1; d < depths.size(); ++d) backup_depths_[d] += depths[d];
    if (!probe_roots_.empty()) probe_backups_.at(g.id-first_id_) = g.tree->completed_simulations();
    const auto player = g.env.to_play();
    const double mean = g.tree->search_value();
    if (report_) g.trials.observe(player,mean,g.env.move_count()+1,options_.resignation.turns);
    if (g.review) {
        auto now = std::chrono::system_clock::now().time_since_epoch();
        g.review->turns.push_back({std::chrono::duration_cast<std::chrono::milliseconds>(now).count(),
                                   g.tree->root_value(), mean, g.tree->completed_simulations()});
    }
    if (g.resignation.observe(player,mean)) {
        g.env.resign();
    } else {
        const auto temperature = options_.search.move_temperature(g.env.board_size(), g.env.move_count());
        SearchMoveResult move;
        measure(options_.profile,timing_.finish_ms,[&] {
            move = finish_search_move(g.env, *g.tree, temperature, g.move_rng);
        });
        if (options_.profile) timing_.root_plays.add(g.env,1);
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
        GameRecord record{.model_step=step_, .rules=g.env.rules(), .move_count=g.env.move_count(),
                          .black_result=result->black_result, .end_reason=result->reason,
                          .record_text=serialize_record_text(g.env.board_size(), g.moves)};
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

void SelfPlay::submit(int slot) {
    auto& g = *games_[slot];
    if (!g.tree) {
        g.anchors.emplace(0,std::make_shared<EncoderInput>(root_observation(g.env)));
        batches_.submit(slot,InferenceKind::RealRoot,g.anchors.at(0));
    } else if (g.leaf.observation.defined()) {
        g.anchors.emplace(g.nodes.child,std::make_shared<EncoderInput>(g.leaf.observation));
        batches_.submit(slot,InferenceKind::SegmentRoot,g.anchors.at(g.nodes.child));
    } else {
        const auto offset = g.leaf.anchor_depth;
        const auto kind = offset ? InferenceKind::SegmentPrefix : InferenceKind::RealPrefix;
        batches_.submit(slot,kind,g.anchors.at(g.nodes.ancestors.at(offset)));
    }
}

void SelfPlay::roots(std::span<const int> slots, const torch::Tensor& memory, const OnFinishedGame& on_game) {
    auto roots = inference_.prepare_encoded(slots,memory);
    torch::Tensor logits;
    bool capture = std::ranges::any_of(slots,[&](int s) { return bool(games_[s]->review); });
    auto rows = predictions(roots.predictions, options_.rules.board_size, capture ? &logits : nullptr);
    for (size_t b = 0; b < slots.size(); ++b) {
        auto& g = *games_[slots[b]];
        const auto limits = draw_search_limits(options_.search,g.budget_rng);
        g.root = roots.handles[b];
        std::vector<ActionId> legal;
        measure(options_.profile,timing_.root_legal_ms,[&] {
            legal = g.env.legal_actions(options_.profile ? &timing_.root_actions : nullptr);
        });
        g.tree = std::make_unique<SearchTree>(g.env.board_size(), legal, rows[b], limits, options_.mcts_selection);
        std::mt19937_64 noise(g.noise_seeds());
        if (g.review) {
            const auto* raw = logits[b].const_data_ptr<float>();
            g.review->logits.assign(raw, raw + g.env.board_size().action_count());
        }
        g.tree->mix_root_noise(options_.search.noise_fraction,options_.search.noise_concentration,noise,
                               g.review ? &g.review->policy : nullptr);
        select_or_play(slots[b],on_game);
    }
}

void SelfPlay::leaves(std::span<const int> slots, const torch::Tensor& memory, const OnFinishedGame& on_game) {
    std::vector<BranchInput> inputs;
    // 等编码结束再借用动作和父节点，队列里不保留跨轮的 span。
    for (int s : slots) {
        auto& g = *games_[s];
        const auto offset = g.leaf.anchor_depth;
        auto actions = std::span<const ActionId>(*g.pending).subspan(offset);
        auto parents = std::span<const int64_t>(g.nodes.ancestors).subspan(offset);
        inputs.push_back({g.root,actions,parents,g.nodes.child});
    }
    auto rows = predictions(inference_.evaluate_segment(inputs,memory),options_.rules.board_size);
    for (size_t b = 0; b < slots.size(); ++b) {
        auto& g = *games_[slots[b]];
        ++new_leaves_[g.pending->size()];
        measure(options_.profile,timing_.complete_ms,[&] {
            g.tree->complete_leaf(g.pending,rows[b],g.leaf.legal);
        });
        select_or_play(slots[b],on_game);
    }
}

void SelfPlay::advance(const OnFinishedGame& on_game) {
    c10::InferenceMode guard;
    for (int s = 0; s < static_cast<int>(games_.size()); ++s) {
        // 槽位在回填前不得换根、选新叶或补位。树和请求均由原 Game 持有。
        if (batches_.pending(s)) continue;
        auto& g = games_[s];
        if (!g && started_ < requested_) {
            GoEnv start = probe_roots_.empty() ? GoEnv(options_.rules,options_.board_impl) : probe_roots_.at(started_);
            std::optional<bool> eligible;
            if (options_.resign_allowed) eligible = std::ranges::binary_search(*options_.resign_allowed,started_);
            g.emplace(std::move(start),first_id_+started_,seeds_(),options_.resignation,eligible);
            if (std::ranges::binary_search(options_.review_games,started_))
                g->review = std::make_unique<Game::Review>();
            ++started_;
        }
        if (g) submit(s);
    }
    batches_.dispatch([&](InferenceKind kind, std::span<const int> slots, const torch::Tensor& memory) {
        if (kind == InferenceKind::RealRoot) roots(slots,memory,on_game);
        else leaves(slots,memory,on_game);
    });
}
}  // namespace xiaqi
