#include "selfplay/selfplay.h"
#include "checkpoint/test_directory.h"
#include "game_replay/game_replay.h"
#include "go_observation/root_observation.h"
#include "model/test_config.h"
#include "training/trainer.h"
#include <catch2/catch_test_macros.hpp>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <set>

namespace xiaqi {
namespace {

// 只有 CLS 含非零特征，真实策略头令 pass 排在第一位。
void prefer_pass(PolicyValueModel& model) {
    torch::NoGradGuard guard;
    for (auto& p : model.parameters()) p.zero_();
    auto p = model.named_parameters();
    p["representation.cls"].fill_(1);
    p["policy.pass.weight"].fill_(.5);
    p["value.first.weight"].fill_(.01);
    p["value.second.weight"].fill_(.01);
}

TEST_CASE("full FP32 softmax can leave no legal mass for search at extreme logit gaps") {
    auto logits = torch::tensor({120.f,0.f,-2.f});
    auto full = logits.softmax(-1);
    SearchPrediction row(kBoard9,0.f);
    std::copy_n(full.const_data_ptr<float>(),3,row.priors.begin());
    const SearchTree tree(kBoard9,std::array{1,2},row,{.budget=1,.max_depth=1});
    REQUIRE(full[1].item<float>() == 0);
    REQUIRE(full[2].item<float>() == 0);
    CHECK(tree.root_edges()[0].prior == .5);
    CHECK(tree.root_edges()[1].prior == .5);
    const double conditional = 1. / (1. + std::exp(-2.));
    CHECK(std::abs(conditional - .880797078) < 1e-9);
    CHECK(conditional - tree.root_edges()[0].prior > .38);
}

TEST_CASE("selfplay rejects mismatched probe roots and malformed observations") {
    PolicyValueModel model(test_model::small());
    std::mt19937_64 seeds(5);
    GoEnv large({BoardSize{19}});
    SelfPlayOptions options;
    options.rules = large.rules();
    CHECK_NOTHROW(options.validate());
    CHECK_THROWS_AS(SelfPlay(model, {}, 1, 0, 1, seeds, {large}), std::invalid_argument);
    CHECK_THROWS_AS(SelfPlay(model, options, 1, 0, 1, seeds, {GoEnv({kBoard9})}), std::invalid_argument);
    CHECK_THROWS_AS(model_root_evaluator(model)(torch::zeros({18,13,9})), std::invalid_argument);
    CHECK_THROWS_AS(EncoderInput(torch::zeros({18,10,10})), std::invalid_argument);
}

TEST_CASE("serial model and batched selfplay yield replayable area-scored games across slot reuse") {
    PolicyValueModel model(test_model::small());
    prefer_pass(model);
    auto evaluate = model_root_evaluator(model);
    for (int n : kBoardSides) {
        CAPTURE(n);
        BoardSize size{n};
        SelfPlayOptions options;
        options.rules = {size};
        options.parallel_games = 2;
        options.search = {.max_depth=3, .fixed_budget=7, .temperature=0};
        for (int max_moves : {1, 6}) {
            options.rules.max_moves = max_moves;
            GoEnv env(options.rules);
            std::mt19937_64 rng(9);
            std::vector<RecordedMove> expected;
            while (auto move = search_and_play(env, evaluate, options.search, rng)) {
                REQUIRE(move->move.action == size.pass());
                expected.push_back(move->move);
            }
            REQUIRE(env.result()->black_margin == -7);
            REQUIRE(env.result()->reason == (max_moves == 1 ? EndReason::MoveLimit : EndReason::TwoPasses));
            for (auto mode : {CacheMode::FullPrefix, CacheMode::RootProjection, CacheMode::Branch}) {
                options.inference_cache = mode;
                const bool fast = mode == CacheMode::RootProjection;
                options.board_impl = fast ? BoardImpl::Fast : BoardImpl::Reference;
                options.mcts_selection = fast ? MctsSelection::RankedRoot : MctsSelection::Full;
                std::mt19937_64 seeds(9);
                SelfPlay task(model, options, 5, 12, 40, seeds);
                std::set<uint64_t> ids;
                while (task.completed() < 5) {
                    task.advance([&](FinishedGame game) {
                        REQUIRE(ids.insert(game.local_id).second);
                        CHECK(game.record.model_step == 12);
                        CHECK(game.record.game_id == 0);
                        CHECK(game.record.rules.board_size == env.board_size());
                        CHECK(game.record.rules.max_moves == max_moves);
                        CHECK(game.record.record_text == serialize_record_text(size, expected));
                        game.record.game_id = game.local_id;
                        auto replay = replay_game(game.record);
                        CHECK(replay.result().reason == env.result()->reason);
                        CHECK(replay.result().black_margin == -7);
                        CHECK(replay.result().black_result == -1);
                    });
                }
                CHECK(ids == std::set<uint64_t>{40,41,42,43,44});
                CHECK(task.active_ids().empty());
                CHECK(task.prepared_roots() == 5 * env.move_count());
                CHECK(task.simulations() == task.prepared_roots() * options.search.fixed_budget);
            }
        }
    }
}

TEST_CASE("equal priors split visits evenly until the value head favors one move") {
    PolicyValueModel model(test_model::small());
    prefer_pass(model);
    torch::NoGradGuard guard;
    auto parameters = model.named_parameters();
    // 让 CLS 的第 0 维仅经 pass 的 Z 到达预测 CLS 的第 1 维，Q、K 为零时各组等权。
    for (auto& p : model.parameters()) p.zero_();
    parameters["representation.cls"][0].fill_(1);
    parameters["dynamics.input.projection.weight"][1][0].fill_(1);
    parameters["prediction.layer_0.cross.v.weight"][1][1].fill_(1);
    parameters["prediction.layer_0.cross.out.weight"][1][1].fill_(1);
    parameters["prediction.layer_0.cross_scale"].fill_(1);
    parameters["value.first.weight"].select(1,1).fill_(1);
    const auto obs = root_observation(GoEnv({kBoard9}));
    for (float weight : {0.f, .1f, -.1f}) {
        CAPTURE(weight);
        // 落点 0 对应零向量，pass 读取 CLS。子节点胜负按下一方计。
        parameters["value.second.weight"].fill_(weight);
        auto root = model_root_evaluator(model)(obs);
        SearchTree tree(kBoard9, std::array{0,kBoard9.pass()}, root.prediction, {600,1});
        while (auto request = tree.next_leaf()) {
            tree.complete_leaf(request, root.evaluate_leaf(*request), std::array{kBoard9.pass()});
        }
        const auto edges = tree.root_edges();
        CHECK(edges[0].prior == .5);
        CHECK(edges[1].prior == .5);
        CHECK(edges[0].mean_value == 0);
        if (weight == 0) {
            CHECK(edges[0].visits == 300);
            CHECK(edges[1].visits == 300);
        } else {
            CHECK((edges[1].mean_value > 0) == (weight < 0));
            CHECK((edges[1].visits > edges[0].visits) == (weight < 0));
        }
    }
}

TEST_CASE("resignation and trials use the backed value with a strict threshold") {
    PolicyValueModel model(test_model::small());
    prefer_pass(model);
    SelfPlayOptions options;
    options.rules.max_moves = 1;
    options.search = {.fixed_budget=1, .temperature=0};
    options.review_games = {0};
    options.trial_resign = true;
    // 唯一一次模拟中黑 pass 后到达手数上限，黑负。阈值相等时继续实走。
    for (bool resign : {false, true}) {
        options.resignation = {.enabled=true,.threshold=resign ? -.90 : -1.,.turns=1,.disable_probability=0};
        std::mt19937_64 seeds(42);
        SelfPlay task(model,options,2,0,0,seeds);
        bool reviewed = false;
        while (task.completed() < 2) {
            task.advance([&](FinishedGame game) {
                CHECK(game.record.end_reason == (resign ? EndReason::Resignation : EndReason::MoveLimit));
                if (!game.review) return;
                reviewed = true;
                const auto& turn = game.review->turns.front();
                CHECK(turn.search_value == -1);
                CHECK(turn.action.has_value() == !resign);
                REQUIRE(game.review->trials);
                for (const auto& hit : game.review->trials->hits) CHECK(hit.turn == 1);
            });
        }
        CHECK(reviewed);
    }
}

TEST_CASE("batched games draw the configured 100 or 600 visits independently at each real root") {
    PolicyValueModel model(test_model::small());
    prefer_pass(model);
    SelfPlayOptions options;
    options.parallel_games = 3;
    options.search = {.max_depth=1, .budget_mode=SearchBudgetMode::Mixed, .temperature=0};
    std::mt19937_64 seeds(76), reference(76);
    std::vector<std::array<int,2>> expected(12);
    for (auto& game : expected) {
        std::mt19937_64 rng(reference());
        for (auto& budget : game) budget = std::bernoulli_distribution(.25)(rng) ? 600 : 100;
    }
    REQUIRE(std::ranges::any_of(expected, [](auto b) { return b[0] != b[1]; }));
    SelfPlay task(model, options, expected.size(), 0, 1, seeds);
    while (task.completed() < static_cast<int>(expected.size())) {
        task.advance([&](FinishedGame game) {
            auto moves = parse_record_text(kBoard9, game.record.record_text);
            REQUIRE(moves.size() == 2);
            const auto& budgets = expected.at(game.local_id-1);
            for (size_t i = 0; i < moves.size(); ++i) {
                int visits = 0;
                for (auto v : moves[i].visits) visits += v.count;
                CHECK(visits == budgets[i]);
            }
            CHECK(game.slow_moves == std::ranges::count(budgets, 600));
            CHECK(game.fast_moves == 2-game.slow_moves);
        });
    }
    CHECK(seeds == reference);
}

TEST_CASE("loading distinct weights at the same step invalidates old handles and matches new full prefixes") {
    test_checkpoint::Directory dir;
    torch::manual_seed(13);
    Trainer trainer(test_model::small());
    auto first = trainer.save_checkpoint(dir.path / "a.pt");
    torch::manual_seed(14);
    Trainer other(test_model::small());
    auto second = other.save_checkpoint(dir.path / "b.pt");
    REQUIRE(first.model_step == second.model_step);
    GoEnv env({kBoard9});
    auto obs = root_observation(env).unsqueeze(0);
    std::array<int,1> slot{0}, action{kBoard9.pass()};
    std::array<int64_t,1> parent{0};
    InferenceRoot stale;
    torch::Tensor old, old_memory;
    for (const auto& file : {first, second}) {
        trainer.load_checkpoint(file.path, LoadMode::Weights);
        c10::InferenceMode guard;
        auto& model = trainer.model();
        SearchInference arena(model,9,1,4,3,CacheMode::Branch);
        EncoderCache memo(arena,model.device(),1,{.across_moves=true});
        REQUIRE_FALSE(memo.lookup(0,std::make_shared<EncoderInput>(obs[0]),EncoderUse::NewMove).defined());
        auto memory = memo.encode_pending(slot);
        CHECK(memo.stats().hits == 0);
        CHECK(torch::allclose(memory,model.encode(obs)));
        if (old_memory.defined()) CHECK_FALSE(torch::allclose(memory,old_memory));
        old_memory = memory;
        auto roots = arena.prepare_encoded(slot,memory);
        auto root = roots.handles.front();
        auto branch = arena.evaluate_segment(std::array{BranchInput{root, action, parent, 1}},memory);
        auto full = model.forward(obs, torch::full({1,1},kBoard9.pass(),torch::kInt64), torch::ones({1},torch::kInt64));
        for (auto field : {&ModelOutput::logits, &ModelOutput::v}) {
            CHECK(torch::allclose(roots.predictions.*field,(full.*field).narrow(1,0,1),1e-4,1e-5));
            CHECK(torch::allclose(branch.*field,(full.*field).narrow(1,1,1),1e-4,1e-5));
        }
        if (old.defined()) {
            CHECK_FALSE(torch::allclose(old,full.logits));
            CHECK_THROWS_AS(arena.release(stale),std::invalid_argument);
        }
        old = full.logits;
        stale = root;
    }
}

TEST_CASE("resignation tracks each player, resets at equality and draws one exemption per game") {
    ResignOptions opts{.enabled=true,.threshold=-.5,.turns=2,.disable_probability=0};
    std::mt19937_64 rng(62), reference(62);
    Resignation rule(opts,rng);
    std::bernoulli_distribution(0)(reference);
    CHECK(rng == reference);
    CHECK_FALSE(rule.observe(Player::Black,-.7));
    CHECK_FALSE(rule.observe(Player::White,-.8));
    CHECK_FALSE(rule.observe(Player::Black,-.5));
    CHECK(rule.observe(Player::White,-.8));
    CHECK_FALSE(rule.observe(Player::Black,-.9));
    opts.disable_probability = 1;
    Resignation exempt(opts,rng);
    auto after_draw = rng;
    for (int i = 0; i < 4; ++i) {
        CHECK_FALSE(exempt.observe(Player::White,-1));
        CHECK_FALSE(exempt.observe(Player::Black,-1));
    }
    CHECK(rng == after_draw);
}

TEST_CASE("review keeps the unmodified root logit and distinguishes terminal values from model values") {
    c10::InferenceMode guard;
    PolicyValueModel model(test_model::small());
    prefer_pass(model);
    model.eval();
    for (int n : kBoardSides) {
        CAPTURE(n);
        BoardSize size{n};
        auto empty = torch::empty({1,0},torch::kInt64);
        auto root = model.forward(root_observation(GoEnv({size})).unsqueeze(0),empty,torch::zeros({1},torch::kInt64));
        auto child = model.forward(root_observation(GoEnv({size})).unsqueeze(0),torch::full({1,1},size.pass(),torch::kInt64),
                                   torch::ones({1},torch::kInt64));
        SelfPlayOptions options;
        options.rules = {size};
        options.search = {.fixed_budget=1, .temperature=0};
        options.parallel_games = 1;
        options.review_games = {1};
        options.trial_resign = true;
        options.resignation = {.enabled=true, .threshold=1, .turns=1, .disable_probability=1};
        std::mt19937_64 seeds(44);
        SelfPlay task(model,options,2,0,40,seeds);
        while (task.completed() < 2) {
            task.advance([&](FinishedGame game) {
                if (game.local_id == 40) {
                    CHECK_FALSE(game.review);
                    return;
                }
                REQUIRE(game.review);
                REQUIRE(game.review->exempt);
                REQUIRE(game.review->turns.size() == 2);
                const auto& first = game.review->turns[0];
                REQUIRE(first.action);
                CHECK(first.action->selected.edge.action == size.pass());
                CHECK(std::abs(first.action->logit - root.logits[0][0][size.pass()].item<float>()) < 1e-5);
                CHECK(std::abs(first.root_value - root.v[0][0].item<float>()) < 1e-5);
                CHECK(std::abs(first.action->selected.child_value - child.v[0][1].item<float>()) < 1e-5);
                CHECK_FALSE(first.action->selected.terminal);
                const auto& last = game.review->turns.back();
                REQUIRE(last.action);
                CHECK(last.action->selected.terminal);
                CHECK(last.action->selected.child_value == -1);
                CHECK(last.search_value == 1);
            });
        }
        REQUIRE(task.trial_report());
        CHECK(task.trial_report()->natural.games == 2);
        CHECK(task.trial_report()->exempt.games == 2);
    }
}

TEST_CASE("round eligibility replaces the exemption draw and applies across reused slots") {
    ResignOptions rule{.enabled=true,.threshold=1,.turns=1,.disable_probability=1};
    std::mt19937_64 seeds(42);
    auto before = seeds;
    CHECK(Resignation(rule, seeds, true).observe(Player::Black,-1));
    CHECK(Resignation(rule, seeds, false).exempt());
    CHECK(seeds == before);

    c10::InferenceMode guard;
    PolicyValueModel model(test_model::small());
    model.eval();
    SelfPlayOptions options;
    options.search.fixed_budget = 1;
    options.rules.max_moves = 2;
    options.parallel_games = 2;
    options.resignation = rule;
    options.trial_resign = true;
    options.resign_allowed = std::vector<int>{3, 0};
    SelfPlay task(model,options,10,0,10,seeds);
    while (task.completed() < 10) {
        task.advance([](FinishedGame game) {
            CHECK((game.record.end_reason == EndReason::Resignation) ==
                  (game.local_id == 10 || game.local_id == 13));
        });
    }
    REQUIRE(task.trial_report());
    CHECK(task.trial_report()->exempt.games == 8);
    CHECK(task.trial_report()->natural.games == 8);
}

TEST_CASE("shadow resignations count the first crossing only and exclude actual resignations") {
    ResignTrials trials;
    trials.observe(Player::Black,-1,1,2);
    trials.observe(Player::White,-.96,2,2);
    trials.observe(Player::Black,-.95,3,2);
    trials.observe(Player::White,-.97,4,2);
    trials.observe(Player::Black,-1,5,2);
    trials.observe(Player::White,-1,6,2);
    REQUIRE(trials.hits[0].turn == 3);
    REQUIRE(trials.hits[0].player == Player::Black);
    REQUIRE(trials.hits[1].turn == 4);
    REQUIRE(trials.hits[1].player == Player::White);
    REQUIRE(trials.hits[2].turn == 0);
    TrialGroup group;
    group.add(trials,{EndReason::MoveLimit,-1},6);
    group.add(trials,{EndReason::TwoPasses,0},8);
    group.add(trials,{EndReason::Resignation,1},6);
    CHECK(group.games == 2);
    CHECK(group.counts[0].losses == 1);
    CHECK(group.counts[1].wins == 1);
    CHECK(group.counts[1].draws == 1);
    CHECK(group.counts[1].turn_sum == 8);
    CHECK(group.counts[1].saved_moves == 8);
}

TEST_CASE("CUDA encoder budget uses only measured free bytes and preserves both reserves") {
    constexpr int64_t gib = 1LL << 30;
    EncoderCacheOptions options{.bytes=2*gib};
    CHECK(options.cuda_limit(0) == 0);
    CHECK(options.cuda_limit(3*gib) == 0);
    CHECK(options.cuda_limit(3*gib+1) == 1);
    CHECK(options.cuda_limit(4*gib) == gib);
    CHECK(options.cuda_limit(6*gib) == 2*gib);
    options.forward_reserve_bytes = 0;
    CHECK(options.cuda_limit(3*gib) == gib);
    options.forward_reserve_bytes = INT64_MAX;
    CHECK(options.cuda_limit(6*gib) == 0);
}

TEST_CASE("encoder cache compares full inputs, isolates games and keeps live storage within the byte limit") {
    c10::InferenceMode guard;
    auto config = test_model::small();
    PolicyValueModel model(config);
    const int64_t bytes = 82LL*config.width*4;
    SearchInference inference(model,9,2,8,5,CacheMode::FullPrefix);
    EncoderCache cache(inference,model.device(),2,{.bytes=4*bytes,.across_moves=true,.trace=true});
    GoEnv game({kBoard9});
    auto obs = root_observation(game);
    auto anchor = std::make_shared<EncoderInput>(obs);
    auto equal = std::make_shared<EncoderInput>(obs.clone());
    auto read = [](EncoderCache& cache, int slot, const Anchor& input, EncoderUse use) {
        auto hit = cache.lookup(slot,input,use);
        return hit.defined() ? hit : cache.encode_pending(std::array{slot})[0];
    };
    auto first = read(cache,0,anchor,EncoderUse::NewMove);
    CHECK(torch::equal(read(cache,0,equal,EncoderUse::RealPrefix),first));
    read(cache,1,equal,EncoderUse::NewMove);
    CHECK(cache.stats().hits == 1);
    REQUIRE(game.play(0));
    auto second = std::make_shared<EncoderInput>(root_observation(game));
    read(cache,0,second,EncoderUse::Segment);
    auto changed_history = root_observation(game);
    changed_history[2][0][1] = 1;
    auto third = std::make_shared<EncoderInput>(changed_history);
    read(cache,0,third,EncoderUse::Segment);
    CHECK(cache.stats().evictions == 1);
    REQUIRE(game.play(40));
    read(cache,1,std::make_shared<EncoderInput>(root_observation(game)),EncoderUse::Segment);
    CHECK(cache.stats().peak == 4*bytes);
    CHECK(cache.stats().boundary_hits == 0);
    cache.end_move(0);
    read(cache,0,third,EncoderUse::NewMove);
    CHECK(cache.stats().hits == 2);
    REQUIRE_FALSE(cache.end_game(0).empty());
    read(cache,0,third,EncoderUse::NewMove);
    CHECK(cache.stats().hits == 2);
    EncoderCache tiny(inference,model.device(),2,{.bytes=2*bytes-1});
    CHECK(tiny.stats().row_bytes == bytes);
    CHECK(tiny.stats().rows_per_slot == 0);
    auto uncached = read(tiny,0,equal,EncoderUse::NewMove);
    CHECK(torch::equal(uncached,first));
    CHECK(tiny.stats().peak == 0);
    EncoderCache exact(inference,model.device(),2,{.bytes=2*bytes});
    CHECK(exact.stats().rows_per_slot == 1);
    CHECK_FALSE(exact.stats().before_release);
    CHECK_FALSE(exact.stats().after_release);
    read(exact,0,anchor,EncoderUse::NewMove);
    CHECK(torch::equal(read(exact,0,equal,EncoderUse::RealPrefix),first));
    CHECK(exact.stats().hits == 1);
    // 大额预算按实际访问分配，缓存命中与手末释放仍遵守原有时序。
    constexpr int64_t budget = 2LL << 30;
    EncoderCache expanded(inference,model.device(),2,{.bytes=budget});
    CHECK(expanded.stats().limit == budget);
    CHECK(expanded.stats().live == 0);
    CHECK(torch::equal(read(expanded,0,anchor,EncoderUse::NewMove),first));
    CHECK(torch::equal(read(expanded,0,equal,EncoderUse::RealPrefix),first));
    CHECK(expanded.stats().hits == 1);
    CHECK(expanded.stats().peak == bytes);
    expanded.end_move(0);
    CHECK(expanded.stats().live == 0);
    CHECK_THROWS_AS(EncoderCache(inference,model.device(),2,{.bytes=-1}),std::invalid_argument);
    CHECK_THROWS_AS(EncoderCache(inference,model.device(),2,{.forward_reserve_bytes=-1}),std::invalid_argument);
}
}  // namespace
}  // namespace xiaqi
