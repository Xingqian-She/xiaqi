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

// CLS 与 ROOT 共线，普通点为零。真实策略头令 pass 排在第一位。
void prefer_pass(MuZeroModel& model) {
    torch::NoGradGuard guard;
    for (auto& p : model.parameters()) p.zero_();
    auto p = model.named_parameters();
    p["encoder.cls"].fill_(1);
    p["decoder.input.root"].fill_(1);
    auto identity = torch::eye(model.config().width);
    for (auto name : {"policy.q.weight", "policy.k.weight", "decoder.input.projection.weight",
                      "value.first.weight", "score.first.weight"}) p[name].copy_(identity);
    p["policy.gain_raw"].fill_(8);
    p["value.second.weight"].fill_(.01);
    p["score.second.weight"].fill_(.1);
}

TEST_CASE("serial model and batched selfplay yield replayable area-scored games across slot reuse") {
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    auto evaluate = model_root_evaluator(model);
    SelfPlayOptions options;
    options.parallel_games = 2;
    options.search = {.max_depth=3, .fixed_budget=7, .temperature=0, .segment_length=0};
    for (int max_moves : {1, 6}) {
        options.rules.max_moves = max_moves;
        GoEnv env(options.rules);
        std::mt19937_64 rng(9);
        std::vector<RecordedMove> expected;
        while (auto move = search_and_play(env, evaluate, options.search, rng)) {
            REQUIRE(move->move.action == kPass);
            expected.push_back(move->move);
        }
        REQUIRE(env.result()->black_margin == -7);
        REQUIRE(env.result()->reason == (max_moves == 1 ? EndReason::MoveLimit : EndReason::TwoPasses));
        for (bool cached : {false, true}) {
            options.use_kv_cache = cached;
            std::mt19937_64 seeds(9);
            SelfPlay task(model, options, 5, 12, 40, seeds);
            std::set<uint64_t> ids;
            while (task.completed() < 5) {
                task.advance([&](FinishedGame game) {
                    REQUIRE(ids.insert(game.local_id).second);
                    CHECK(game.record.model_step == 12);
                    CHECK(game.record.game_id == 0);
                    CHECK(game.record.record_text == serialize_record_text(expected));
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

TEST_CASE("changing only the score prediction leaves branches priors visits and backed-up values identical") {
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    GoEnv env;
    auto observation = root_observation(env);
    auto search = [&] {
        auto root = model_root_evaluator(model)(observation);
        SearchTree tree(env.legal_actions(), root.prediction, {18, 3});
        std::vector<std::vector<ActionId>> paths;
        while (auto request = tree.next_leaf()) {
            paths.push_back(*request);
            tree.complete_leaf(request, root.evaluate_leaf(*request));
        }
        return std::pair(paths, tree.root_edges());
    };
    auto score = [&] {
        c10::InferenceMode guard;
        auto actions = torch::empty({1,0}, torch::kInt64);
        return model.forward(observation.unsqueeze(0), actions, torch::zeros({1},torch::kInt64)).d.item<float>();
    };
    auto [paths, edges] = search();
    REQUIRE(score() > 0);
    {
        torch::NoGradGuard guard;
        model.named_parameters()["score.second.weight"].neg_();
    }
    REQUIRE(score() < 0);
    auto [changed_paths, changed_edges] = search();
    CHECK(changed_paths == paths);
    REQUIRE(changed_edges.size() == edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        CHECK(edges[i].prior == changed_edges[i].prior);
        CHECK(edges[i].visits == changed_edges[i].visits);
        CHECK(edges[i].mean_value == changed_edges[i].mean_value);
    }
}

TEST_CASE("batched games draw the configured 100 or 400 visits independently at each real root") {
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    SelfPlayOptions options;
    options.parallel_games = 3;
    options.search = {.max_depth=1, .budget_mode=SearchBudgetMode::Mixed, .temperature=0, .segment_length=0};
    std::mt19937_64 seeds(76), reference(76);
    std::vector<std::array<int,2>> expected(12);
    for (auto& game : expected) {
        std::mt19937_64 rng(reference());
        for (auto& budget : game) budget = std::bernoulli_distribution(.2)(rng) ? 400 : 100;
    }
    REQUIRE(std::ranges::any_of(expected, [](auto b) { return b[0] != b[1]; }));
    SelfPlay task(model, options, expected.size(), 0, 1, seeds);
    while (task.completed() < static_cast<int>(expected.size())) {
        task.advance([&](FinishedGame game) {
            auto moves = parse_record_text(game.record.record_text);
            REQUIRE(moves.size() == 2);
            const auto& budgets = expected.at(game.local_id-1);
            for (size_t i = 0; i < moves.size(); ++i) {
                int visits = 0;
                for (auto v : moves[i].visits) visits += v.count;
                CHECK(visits == budgets[i]);
            }
            CHECK(game.slow_moves == std::ranges::count(budgets, 400));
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
    GoEnv env;
    auto obs = root_observation(env).unsqueeze(0);
    std::array<int,1> slot{0}, action{kPass};
    std::array<int64_t,1> parent{0};
    InferenceRoot stale;
    torch::Tensor old, old_memory;
    for (const auto& file : {first, second}) {
        trainer.load_checkpoint(file.path, LoadMode::Weights);
        c10::InferenceMode guard;
        auto& model = trainer.model();
        SearchInference segmented(model,9,1,4,3,false,true);
        EncoderCache memo(segmented,model.device(),1,{.across_moves=true});
        std::array<Anchor,1> anchors{std::make_shared<EncoderInput>(obs[0])};
        auto memory = memo.resolve(slot,anchors,true,true);
        CHECK(memo.stats().hits == 0);
        CHECK(torch::allclose(memory,model.encode(obs)));
        if (old_memory.defined()) CHECK_FALSE(torch::allclose(memory,old_memory));
        old_memory = memory;
        SearchInference arena(model, 9, 1, 4, 3, true);
        auto roots = arena.prepare(slot, obs);
        auto root = roots.handles.front();
        auto branch = arena.evaluate(std::array{BranchInput{root, action, parent, 1}});
        auto full = model.forward(obs, torch::full({1,1},kPass,torch::kInt64), torch::ones({1},torch::kInt64));
        for (auto field : {&ModelOutput::hidden, &ModelOutput::logits, &ModelOutput::v, &ModelOutput::d}) {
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
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    model.eval();
    auto empty = torch::empty({1,0},torch::kInt64);
    auto root = model.forward(root_observation(GoEnv{}).unsqueeze(0),empty,torch::zeros({1},torch::kInt64));
    auto child = model.forward(root_observation(GoEnv{}).unsqueeze(0),torch::full({1,1},kPass,torch::kInt64),
                               torch::ones({1},torch::kInt64));
    SelfPlayOptions options;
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
            CHECK(first.action->selected.edge.action == kPass);
            CHECK(std::abs(first.action->logit - root.logits[0][0][kPass].item<float>()) < 1e-5);
            CHECK(std::abs(first.value - root.v[0][0].item<float>()) < 1e-5);
            CHECK(std::abs(first.action->selected.child_value - child.v[0][1].item<float>()) < 1e-5);
            CHECK_FALSE(first.action->selected.terminal);
            const auto& last = game.review->turns.back();
            REQUIRE(last.action);
            CHECK(last.action->selected.terminal);
            CHECK(last.action->selected.child_value == -1);
            CHECK(last.mean == 1);
        });
    }
    REQUIRE(task.trial_report());
    CHECK(task.trial_report()->natural.games == 2);
    CHECK(task.trial_report()->exempt.games == 2);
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

TEST_CASE("encoder cache compares full inputs, isolates games and keeps live storage within the byte limit") {
    c10::InferenceMode guard;
    auto config = test_model::small();
    MuZeroModel model(config);
    const int64_t bytes = 82LL*config.width*4;
    SearchInference inference(model,9,2,8,5,false,true);
    EncoderCache cache(inference,model.device(),2,{.bytes=4*bytes,.across_moves=true,.trace=true});
    GoEnv game;
    auto obs = root_observation(game);
    auto anchor = std::make_shared<EncoderInput>(obs);
    auto equal = std::make_shared<EncoderInput>(obs.clone());
    auto read = [&](int slot, Anchor input, bool real, bool start=false) {
        return cache.resolve(std::array{slot},std::array<Anchor,1>{std::move(input)},real,start);
    };
    auto first = read(0,anchor,true,true);
    CHECK(torch::equal(read(0,equal,true),first));
    read(1,equal,true,true);
    CHECK(cache.stats().hits == 1);
    REQUIRE(game.play(0));
    auto second = std::make_shared<EncoderInput>(root_observation(game));
    read(0,second,false);
    auto changed_history = root_observation(game);
    changed_history[2][0][1] = 1;
    auto third = std::make_shared<EncoderInput>(changed_history);
    read(0,third,false);
    CHECK(cache.stats().evictions == 1);
    REQUIRE(game.play(40));
    read(1,std::make_shared<EncoderInput>(root_observation(game)),false);
    CHECK(cache.stats().peak == 4*bytes);
    CHECK(cache.stats().boundary_hits == 0);
    cache.end_move(0);
    read(0,third,true,true);
    CHECK(cache.stats().hits == 2);
    REQUIRE_FALSE(cache.end_game(0).empty());
    read(0,third,true,true);
    CHECK(cache.stats().hits == 2);
    EncoderCache tiny(inference,model.device(),2,{.bytes=bytes});
    auto uncached = tiny.resolve(std::array{0},std::array<Anchor,1>{equal},true,true);
    CHECK(torch::equal(uncached,first));
    CHECK(tiny.stats().peak == 0);
    CHECK_THROWS(EncoderCache(inference,model.device(),2,{.bytes=(256LL<<20)+1}));
}
}  // namespace
}  // namespace xiaqi
