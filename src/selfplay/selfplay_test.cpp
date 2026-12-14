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
    options.search = {.max_depth=3, .fixed_budget=7, .temperature=0};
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

TEST_CASE("score readout breaks a policy and win-loss tie, belief weights stay off the search path") {
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    torch::NoGradGuard guard;
    auto parameters = model.named_parameters();
    parameters["policy.q.weight"].zero_();
    parameters["value.second.weight"].zero_();
    parameters["score.second.weight"][1].zero_();
    GoEnv env;
    auto search = [&] {
        auto root = model_root_evaluator(model)(root_observation(env));
        SearchTree tree(std::array{0,kPass}, root.prediction, {600,1});
        while (auto request = tree.next_leaf()) {
            auto child = root.evaluate_leaf(*request);
            REQUIRE(child.value == 0);
            tree.complete_leaf(request,child,std::array{kPass});
        }
        CHECK(tree.search_value() == 0);
        auto edges = tree.root_edges();
        for (auto& edge : edges) {
            CHECK(edge.prior == .5);
            CHECK(edge.mean_value == 0);
        }
        return edges;
    };
    auto before = search();
    REQUIRE(before[0].mean_utility > before[1].mean_utility);
    CHECK(before[0].visits > before[1].visits);
    parameters["score.second.weight"][0].neg_();
    auto after = search();
    REQUIRE(after[0].mean_utility < after[1].mean_utility);
    CHECK(after[0].visits < after[1].visits);
    parameters["belief.readout.weight"].fill_(std::numeric_limits<float>::quiet_NaN());
    auto isolated = search();
    CHECK(isolated[0].visits == after[0].visits);
    CHECK(isolated[0].mean_utility == after[0].mean_utility);

    // 两着在中心下方。均值固定时，方差增大会减轻负效用，暴露近似的风险偏好。
    parameters["score.second.weight"][0].fill_(.01);
    auto narrow = search();
    parameters["score.second.weight"][1].fill_(.15);
    auto wide = search();
    CHECK(narrow[0].score_mean == wide[0].score_mean);
    CHECK(narrow[1].score_mean == wide[1].score_mean);
    CHECK(narrow[1].score_stdev() < wide[1].score_stdev());
    CHECK(narrow[0].visits > narrow[1].visits);
    CHECK(wide[0].visits < wide[1].visits);
}

TEST_CASE("resignation and trials read win-loss even when the terminal utility crosses a threshold") {
    MuZeroModel model(test_model::small());
    prefer_pass(model);
    SelfPlayOptions options;
    options.rules.max_moves = 1;
    options.search = {.fixed_budget=1, .temperature=0};
    options.review_games = {0};
    options.trial_resign = true;
    // 同一手 pass 后黑负 7 目。只改变根预测的分差均值，让综合效用分居试算阈值两侧。
    for (bool predicts_loss : {false, true}) {
        torch::NoGradGuard guard;
        model.named_parameters()["score.second.weight"][0].fill_(predicts_loss ? -.1 : .1);
        options.resignation = {.enabled=true,.threshold=predicts_loss ? -.90 : -1.,.turns=1,.disable_probability=0};
        std::mt19937_64 seeds(42);
        SelfPlay task(model,options,2,0,0,seeds);
        bool reviewed = false;
        while (task.completed() < 2) {
            task.advance([&](FinishedGame game) {
                CHECK(game.record.end_reason == (predicts_loss ? EndReason::Resignation : EndReason::MoveLimit));
                if (!game.review) return;
                reviewed = true;
                const auto& turn = game.review->turns.front();
                CHECK(turn.backed.mean_value == -1);
                CHECK(turn.backed.score_mean == -7);
                if (predicts_loss) {
                    CHECK(turn.backed.mean_utility > -.90);
                    CHECK_FALSE(turn.action);
                } else {
                    CHECK(turn.backed.mean_utility < -1);
                    CHECK(turn.action.has_value());
                }
                REQUIRE(game.review->trials);
                for (const auto& hit : game.review->trials->hits) CHECK(hit.turn == 1);
            });
        }
        CHECK(reviewed);
    }
}

TEST_CASE("batched games draw the configured 100 or 600 visits independently at each real root") {
    MuZeroModel model(test_model::small());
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
            auto moves = parse_record_text(game.record.record_text);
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
        SearchInference arena(model,9,1,4,3,true);
        EncoderCache memo(arena,model.device(),1,{.across_moves=true});
        std::array<Anchor,1> anchors{std::make_shared<EncoderInput>(obs[0])};
        auto memory = memo.resolve(slot,anchors,true,true);
        CHECK(memo.stats().hits == 0);
        CHECK(torch::allclose(memory,model.encode(obs)));
        if (old_memory.defined()) CHECK_FALSE(torch::allclose(memory,old_memory));
        old_memory = memory;
        auto roots = arena.prepare_encoded(slot,memory);
        auto root = roots.handles.front();
        auto branch = arena.evaluate_segment(std::array{BranchInput{root, action, parent, 1}},memory);
        auto full = model.forward(obs, torch::full({1,1},kPass,torch::kInt64), torch::ones({1},torch::kInt64));
        for (auto field : {&ModelOutput::hidden, &ModelOutput::logits, &ModelOutput::v, &ModelOutput::score_mean, &ModelOutput::score_stdev}) {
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
            CHECK(std::abs(first.initial.mean_value - root.v[0][0].item<float>()) < 1e-5);
            CHECK(std::abs(first.action->selected.child_value - child.v[0][1].item<float>()) < 1e-5);
            CHECK_FALSE(first.action->selected.terminal);
            const auto& last = game.review->turns.back();
            REQUIRE(last.action);
            CHECK(last.action->selected.terminal);
            CHECK(last.action->selected.child_value == -1);
            CHECK(last.backed.mean_value == 1);
            CHECK(last.backed.mean_utility != last.backed.mean_value);
            CHECK(last.backed.score_mean == 7);
            CHECK(last.backed.score_stdev() == 0);
        });
    }
    REQUIRE(task.trial_report());
    CHECK(task.trial_report()->natural.games == 2);
    CHECK(task.trial_report()->exempt.games == 2);
}

TEST_CASE("round eligibility replaces the exemption draw and applies across reused slots") {
    ResignOptions rule{.enabled=true,.threshold=1,.turns=1,.disable_probability=1};
    std::mt19937_64 seeds(42);
    auto before = seeds;
    CHECK(Resignation(rule, seeds, true).observe(Player::Black,-1));
    CHECK(Resignation(rule, seeds, false).exempt());
    CHECK(seeds == before);

    c10::InferenceMode guard;
    MuZeroModel model(test_model::small());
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

TEST_CASE("encoder cache compares full inputs, isolates games and keeps live storage within the byte limit") {
    c10::InferenceMode guard;
    auto config = test_model::small();
    MuZeroModel model(config);
    const int64_t bytes = 82LL*config.width*4;
    SearchInference inference(model,9,2,8,5,false);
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
    // 大额预算按实际访问分配，缓存命中与手末释放仍遵守原有时序。
    constexpr int64_t budget = 2LL << 30;
    EncoderCache expanded(inference,model.device(),2,{.bytes=budget});
    CHECK(expanded.stats().limit == budget);
    CHECK(expanded.stats().live == 0);
    CHECK(torch::equal(expanded.resolve(std::array{0},std::array<Anchor,1>{anchor},true,true),first));
    CHECK(torch::equal(expanded.resolve(std::array{0},std::array<Anchor,1>{equal},true,false),first));
    CHECK(expanded.stats().hits == 1);
    CHECK(expanded.stats().peak == bytes);
    expanded.end_move(0);
    CHECK(expanded.stats().live == 0);
    CHECK_THROWS_AS(EncoderCache(inference,model.device(),2,{.bytes=-1}),std::invalid_argument);
    CHECK_THROWS_AS(EncoderCache(inference,model.device(),2,{.forward_reserve_bytes=-1}),std::invalid_argument);
}
}  // namespace
}  // namespace xiaqi
