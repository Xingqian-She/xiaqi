#include "selfplay/selfplay.h"
#include "game_replay/game_replay.h"
#include "go_observation/root_observation.h"
#include "model/test_config.h"
#include <catch2/catch_test_macros.hpp>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <array>

namespace xiaqi {
namespace {
using Kind = InferenceKind;
using Histogram = std::map<int64_t,int64_t>;

torch::Tensor opening_observation(int action) {
    GoEnv env({kBoard9});
    if (!env.play(action)) throw std::logic_error("invalid test opening");
    return root_observation(env);
}

Anchor opening(int action) {
    return std::make_shared<EncoderInput>(opening_observation(action));
}

TEST_CASE("corner and tengen stay paired with their own D4 query across hits misses and reversed rows") {
    c10::InferenceMode guard;
    torch::manual_seed(61);
    PolicyValueModel model(test_model::small());
    model.eval();
    auto obs = torch::stack({opening_observation(0),opening_observation(40)});
    std::array<torch::Tensor,2> expected;
    std::array<ModelOutput,2> reference;
    std::array<int,1> d4{kBoard9.parse_gtp_vertex("D4").value()};
    std::array<int64_t,1> parent{0};
    for (int s : {0,1}) {
        auto input = obs.narrow(0,s,1);
        expected[s] = model.encode(input)[0];
        reference[s] = model.forward(input,torch::tensor({{30}},torch::kInt64),torch::ones({1},torch::kInt64));
    }
    REQUIRE_FALSE(torch::allclose(expected[0],expected[1]));
    REQUIRE_FALSE(torch::allclose(reference[0].logits,reference[1].logits));
    for (auto mode : {CacheMode::FullPrefix,CacheMode::Branch}) {
        for (bool reverse : {false,true}) {
            SearchInference inference(model,9,2,5,5,mode);
            EncoderCache cache(inference,model.device(),2,{});
            InferenceBatches queue(cache,{});
            auto roots = inference.prepare_encoded(std::array{0,1},inference.encode(obs));
            REQUIRE_FALSE(cache.lookup(0,opening(0),EncoderUse::NewMove).defined());
            cache.encode_pending(std::array{0});
            auto order = reverse ? std::array{1,0} : std::array{0,1};
            for (int s : order) queue.submit(s,Kind::RealPrefix,opening(s ? 40 : 0));
            REQUIRE(queue.queued() == 1);
            REQUIRE(cache.stats().hits == 1);
            int returned = 0;
            queue.dispatch([&](Kind kind, std::span<const int> slots, const torch::Tensor& rows) {
                REQUIRE(kind == Kind::RealPrefix);
                REQUIRE(slots.size() == 2);
                // 只在测试中用原棋局编码检查回填。故意只换 H₀ 必须在调用树的回传前被发现。
                auto paired = [&](const torch::Tensor& h) {
                    return torch::allclose(h[0],expected[order[0]],1e-4,1e-5)
                        && torch::allclose(h[1],expected[order[1]],1e-4,1e-5);
                };
                auto memory = slots[0] == order[0] ? rows : rows.flip({0});
                CHECK_FALSE(paired(memory.flip({0})));
                REQUIRE(paired(memory));
                std::array requests{BranchInput{roots.handles[order[0]],d4,parent,1},
                                    BranchInput{roots.handles[order[1]],d4,parent,1}};
                auto out = inference.evaluate_segment(requests,memory);
                for (int b : {0,1}) {
                    int s = order[b];
                    auto logits = reference[s].logits[0][1];
                    REQUIRE(torch::allclose(out.logits[b][0],logits,1e-4,1e-5));
                    REQUIRE(torch::allclose(out.v[b][0],reference[s].v[0][1],1e-4,1e-5));
                    GoEnv env({kBoard9});
                    REQUIRE(env.play(s ? 40 : 0));
                    REQUIRE(env.play(d4.front()));
                    auto legal = env.legal_actions();
                    auto raw = out.logits[b][0].softmax(-1);
                    SearchPrediction row(kBoard9,out.v[b][0].item<float>());
                    std::copy_n(raw.const_data_ptr<float>(),82,row.priors.begin());
                    auto edges = SearchTree(kBoard9,legal,row,{1,1}).root_edges();
                    // 独立参考只对合法点和 pass 的双精度分数归一，本例没有下溢。
                    double sum = 0;
                    for (auto a : legal) sum += std::exp(logits[a].item<double>());
                    REQUIRE(edges.size() == legal.size());
                    for (auto e : edges) CHECK(std::abs(e.prior-std::exp(logits[e.action].item<double>())/sum) < 1e-6);
                    ++returned;
                }
            });
            CHECK(returned == 2);
        }
    }
}

TEST_CASE("all distinct opening rows are encoded before the first decoder even with unequal caps") {
    c10::InferenceMode guard;
    torch::manual_seed(24);
    PolicyValueModel model(test_model::small());
    model.eval();
    std::vector<GoEnv> positions;
    std::vector<torch::Tensor> reference;
    for (int a : {0,4,40,79,80}) {
        GoEnv env({kBoard9});
        REQUIRE(env.play(a));
        positions.push_back(env);
        reference.push_back(model.encode(root_observation(env).unsqueeze(0))[0]);
    }
    REQUIRE_FALSE(torch::allclose(reference[0],reference[1]));
    for (int cap : {2,3}) {
        const int decoder_cap = 5-cap;
        const Histogram twos{{2,2},{1,1}}, threes{{3,1},{2,1}};
        const auto& enc = cap == 2 ? twos : threes;
        const auto& dec = decoder_cap == 2 ? twos : threes;
        SearchInference inference(model,9,5,4,2,CacheMode::Branch);
        EncoderCache cache(inference,model.device(),5,{});
        BatchingOptions limits{.encoder_batch_size=cap,.decoder_batch_size=decoder_cap};
        InferenceBatches batches(cache,limits);
        for (int s = 0; s < 5; ++s)
            batches.submit(s,Kind::RealRoot,std::make_shared<EncoderInput>(root_observation(positions[s])));
        int next = 0;
        batches.dispatch([&](Kind kind, std::span<const int> slots, const torch::Tensor& memory) {
            CHECK(kind == Kind::RealRoot);
            REQUIRE(inference.stats().encoder.batch_sizes == enc);
            for (size_t i = 0; i < slots.size(); ++i) {
                REQUIRE(slots[i] == next++);
                CHECK(torch::allclose(memory[i],reference[slots[i]],1e-4,1e-5));
            }
            inference.prepare_encoded(slots,memory);
        });
        CHECK(next == 5);
        CHECK(inference.stats().root_decoder.batch_sizes == dec);
        CHECK(batches.stats().initial == 1);
        CHECK(batches.stats().wait_rounds == Histogram{{0,5}});

        // 同一组非空起点通过完整探测入口，每盘只搜一手，不交付棋谱。
        SelfPlayOptions options;
        options.batching = limits;
        options.search.fixed_budget = 1;
        std::mt19937_64 seeds(12);
        SelfPlay task(model,options,5,0,1,seeds,positions);
        task.advance({});
        CHECK(task.inference_stats().encoder.batch_sizes == enc);
        CHECK(task.inference_stats().root_decoder.batch_sizes == dec);
        task.advance({});
        CHECK(task.completed() == 5);
        CHECK(task.simulations() == 5);
    }
}

TEST_CASE("encoder waits at most eight productive rounds and does not look up a miss twice") {
    c10::InferenceMode guard;
    PolicyValueModel model(test_model::small());
    SearchInference inference(model,9,3,16,2,CacheMode::Branch);
    EncoderCache cache(inference,model.device(),3,{.trace=true});
    InferenceBatches batches(cache,{});
    const auto root = opening(0);
    auto dispatch = [&](bool check_rows = false) {
        std::vector<int> decoded;
        batches.dispatch([&](Kind kind, std::span<const int> slots, const torch::Tensor& memory) {
            if (check_rows) {
                // 队列依次为槽 1、0，槽 2 命中。三类解码必须用各自的观测，不能按槽号分发编码行。
                const std::array actions{12,5,0};
                const std::array kinds{Kind::RealRoot,Kind::SegmentRoot,Kind::RealPrefix};
                REQUIRE(slots.size() == 1);
                int s = slots.front();
                CHECK(kind == kinds.at(s));
                auto expected = model.encode(opening_observation(actions.at(s)).unsqueeze(0));
                CHECK(torch::allclose(memory,expected,1e-4,1e-5));
            }
            decoded.insert(decoded.end(),slots.begin(),slots.end());
        });
        std::ranges::sort(decoded);
        return decoded;
    };
    for (int s = 0; s < 3; ++s) batches.submit(s,Kind::RealRoot,root);
    REQUIRE(dispatch() == std::vector<int>{0,1,2});
    batches.submit(1,Kind::SegmentRoot,opening(5));
    CHECK_THROWS_AS(batches.submit(1,Kind::RealPrefix,root),std::logic_error);
    CHECK_THROWS_AS(cache.lookup(1,root,EncoderUse::RealPrefix),std::logic_error);
    CHECK_THROWS_AS(cache.end_move(1),std::logic_error);
    CHECK_THROWS_AS(cache.end_game(1),std::logic_error);
    CHECK_THROWS_AS(cache.encode_pending(std::array{1,1}),std::invalid_argument);
    CHECK_THROWS_AS(cache.encode_pending(std::array{1,0}),std::invalid_argument);
    for (int r = 0; r < 8; ++r) {
        // 新到达的请求来自编号更小的槽，不能重置最早请求的时钟。
        if (r == 6) {
            cache.end_move(0);
            batches.submit(0,Kind::RealRoot,opening(12));
        }
        batches.submit(2,Kind::RealPrefix,root);
        CHECK(dispatch() == std::vector<int>{2});
        CHECK(batches.pending(1));
        CHECK(inference.stats().encoder.samples == 3);
    }
    batches.submit(2,Kind::RealPrefix,root);
    CHECK(dispatch(true) == std::vector<int>{0,1,2});
    CHECK(batches.queued() == 0);
    CHECK(batches.stats().max_wait == 1);
    CHECK(batches.stats().wait_rounds == Histogram{{0,3},{2,1},{8,1}});
    CHECK(inference.stats().encoder.batch_sizes == Histogram{{3,1},{2,1}});
    CHECK(cache.stats().requests == 14);
    CHECK(cache.stats().hits == 9);
    CHECK(cache.stats().boundary_requests == 1);
    CHECK(cache.end_game(1) == std::vector<int>{-1,0,1});
}

TEST_CASE("full encoder dispatches across sources and a lone tail never stalls") {
    c10::InferenceMode guard;
    PolicyValueModel model(test_model::small());
    for (int cap : {1,2,5}) {
        CAPTURE(cap);
        SearchInference inference(model,9,5,4,2,CacheMode::Branch);
        EncoderCache cache(inference,model.device(),5,{});
        InferenceBatches batches(cache,{.encoder_batch_size=cap});
        const auto root = opening(3);
        int decoded = 0;
        auto count = [&](Kind, std::span<const int> slots, const torch::Tensor&) { decoded += int(slots.size()); };
        for (int s = 0; s < 5; ++s) batches.submit(s,Kind::RealRoot,root);
        batches.dispatch(count);
        const auto before = inference.stats().encoder.batches;
        // 一盘换根，一至三盘换段，最后一盘始终命中。上限为 2 时继承门槛 4 也立即发出。
        const int trigger = cap == 5 ? 4 : cap;
        cache.end_move(0);
        batches.submit(0,Kind::RealRoot,opening(1));
        for (int s = 1; s < trigger; ++s) batches.submit(s,Kind::SegmentRoot,opening(10+s));
        batches.submit(4,Kind::RealPrefix,root);
        batches.dispatch(count);
        CHECK(batches.stats().threshold == 1);
        CHECK(inference.stats().encoder.batches == before + 1);
        CHECK(inference.stats().encoder.samples == 5 + trigger);
        CHECK(decoded == 5 + trigger + 1);
        batches.submit(4,Kind::SegmentRoot,opening(21));
        batches.dispatch(count);
        CHECK(batches.queued() == 0);
        CHECK(batches.stats().no_ready == (cap == 1 ? 0 : 1));
    }
}
TEST_CASE("destroying a task with a pending root isolates reused slots from other sizes and weights") {
    c10::InferenceMode guard;
    torch::manual_seed(71);
    PolicyValueModel model(test_model::small());
    SelfPlayOptions options;
    options.parallel_games = 2;
    options.rules.max_moves = 2;
    options.search = {.max_depth=1, .budget_mode=SearchBudgetMode::Mixed, .fast_budget=1, .slow_budget=32,
                      .slow_probability=.5};
    std::mt19937_64 seeds(42);
    {
        SelfPlay interrupted(model,options,2,0,1,seeds);
        for (int r = 0; r < 3; ++r) interrupted.advance([](FinishedGame) { FAIL("unexpected early finish"); });
        REQUIRE(interrupted.queued_encodings() == 1);
        REQUIRE(interrupted.encoder_stats().requests == interrupted.encoder_stats().hits +
                interrupted.inference_stats().encoder.samples + 1);
    }
    // 同一模型换权重，步数与请求内编号都不变。新任务的每盘首行都要重新编码。
    for (auto& p : model.parameters()) p.zero_();
    for (int side : {19,9}) {
        options.rules = {.board_size=BoardSize{side}, .max_moves=2};
        options.review_games = {0};
        SelfPlay next(model,options,2,0,1,seeds);
        int received = 0;
        while (next.completed() < 2) {
            REQUIRE(next.batching_stats().rounds < 100);
            next.advance([&](FinishedGame game) {
                CHECK(game.record.rules.board_size.side() == side);
                if (game.local_id == 1) {
                    REQUIRE(game.review);
                    REQUIRE_FALSE(game.review->turns.empty());
                    REQUIRE(game.review->turns.front().action);
                    CHECK(game.review->turns.front().root_value == 0);
                    CHECK(game.review->turns.front().action->logit == 0);
                }
                ++received;
            });
        }
        CHECK(received == 2);
        CHECK(next.queued_encodings() == 0);
        CHECK(next.inference_stats().encoder.samples == 4);
        CHECK(next.batching_stats().initial == 1);
    }
}

TEST_CASE("waiting and immediate mixed searches agree per opening through replacements and eviction") {
    c10::InferenceMode guard;
    PolicyValueModel model(test_model::small());
    // 每行确定的均匀先验与零价值。用真实逐盘噪声、预算和温度随机流打散各盘进度。
    for (auto& p : model.parameters()) p.zero_();
    SelfPlayOptions options;
    options.parallel_games = 5;
    options.rules.max_moves = 6;
    options.search = {.max_depth=3, .budget_mode=SearchBudgetMode::Mixed, .fast_budget=1, .slow_budget=16,
                      .slow_probability=.5, .segment_length=2, .noise_fraction=.8, .noise_concentration=1};
    options.encoder_cache.trace = true;
    constexpr int games = 13;
    std::map<uint64_t,FinishedGame> expected;
    auto run = [&](bool reference) {
        std::mt19937_64 seeds(42);
        SelfPlay task(model,options,games,0,1,seeds);
        std::map<uint64_t,FinishedGame> played;
        bool advanced = false;
        while (task.completed() < games) {
            REQUIRE(task.batching_stats().rounds < 2000);
            auto before = task.queued_encodings();
            auto prefix = task.inference_stats().prefix_decoder.samples;
            task.advance([&](FinishedGame game) {
                game.record.game_id = game.local_id;
                REQUIRE(played.emplace(game.local_id,std::move(game)).second);
            });
            if (before && task.queued_encodings() && task.inference_stats().prefix_decoder.samples > prefix)
                advanced = true;
        }
        REQUIRE(played.size() == games);
        CHECK(task.queued_encodings() == 0);
        const auto& stats = task.inference_stats();
        auto cache = task.encoder_stats();
        CHECK(cache.requests == stats.root_decoder.samples + stats.prefix_decoder.samples);
        CHECK(cache.requests == stats.encoder.samples + cache.hits);
        CHECK(cache.live == 0);
        CHECK(cache.peak <= cache.limit);
        CHECK(cache.boundary_requests > 0);
        int64_t visits = 0, requests = 0;
        for (auto& [id,game] : played) {
            CAPTURE(id);
            auto& record = game.record;
            CHECK(replay_game(record).result().black_result == record.black_result);
            CHECK(game.fast_moves + game.slow_moves == record.move_count);
            visits += game.fast_moves + 16 * game.slow_moves;
            requests += std::ranges::count_if(game.encoder_trace,[](int v) { return v >= 0; });
            if (reference) continue;
            const auto& same = expected.at(id);
            // 引擎按动作编号保存每手实走和所有非零根边的原始访问次数。
            CHECK(record.record_text == same.record.record_text);
            CHECK(record.black_result == same.record.black_result);
            CHECK(record.end_reason == same.record.end_reason);
            CHECK(game.fast_moves == same.fast_moves);
            CHECK(game.slow_moves == same.slow_moves);
            CHECK(game.encoder_trace == same.encoder_trace);
        }
        CHECK(visits == task.simulations());
        CHECK(requests == cache.requests);
        if (reference) {
            CHECK(task.batching_stats().wait_rounds == Histogram{{0,stats.encoder.samples}});
            expected = std::move(played);
        } else if (options.encoder_cache.bytes) {
            CHECK(advanced);
            CHECK(cache.evictions > 0);
            CHECK(cache.hits > 0);
            CHECK(task.batching_stats().wait_rounds.rbegin()->first <= 8);
        } else {
            CHECK(cache.hits == 0);
            CHECK(task.batching_stats().wait_rounds == Histogram{{0,stats.encoder.samples}});
        }
    };
    options.batching.encoder_max_wait_rounds = 0;
    run(true);
    options.batching.encoder_max_wait_rounds = 8;
    options.encoder_cache.bytes = options.parallel_games * 2 * 82 * model.config().width * 4;
    run(false);
    options.encoder_cache.bytes = 0;
    run(false);  // 保持分支 KV 开启，单独对照 Encoder 直算。
    options.inference_cache = CacheMode::FullPrefix;
    run(false);
}
TEST_CASE("return to an evicted segment after two boundaries and reuse only its branch history") {
    c10::InferenceMode guard;
    torch::manual_seed(151);
    PolicyValueModel model(test_model::small());
    model.eval();
    GoEnv env({kBoard9});
    auto initial = root_observation(env);
    for (int a : {0,1,2,3,4}) REQUIRE(env.play(a));
    auto fifth = root_observation(env);
    for (int a : {5,6,7,8,9}) REQUIRE(env.play(a));
    auto tenth = root_observation(env);
    for (auto mode : {CacheMode::FullPrefix,CacheMode::Branch}) {
        SearchInference arena(model,9,1,12,5,mode);
        // 只容纳真实根和一个段起点。第五手与第十手必须相互淘汰。
        EncoderCache cache(arena,model.device(),1,{.bytes=2*82*32*4});
        REQUIRE(cache.stats().rows_per_slot == 2);
        auto miss = [&](const torch::Tensor& obs, EncoderUse use) {
            REQUIRE_FALSE(cache.lookup(0,std::make_shared<EncoderInput>(obs),use).defined());
            return cache.encode_pending(std::array{0});
        };
        auto root = arena.prepare_encoded(std::array{0},miss(initial,EncoderUse::NewMove)).handles.at(0);
        auto check = [&](const torch::Tensor& obs, const BranchInput& leaf, const torch::Tensor& row) {
            auto out = arena.evaluate_segment(std::array{leaf},row);
            std::vector<int64_t> moves(leaf.actions.begin(),leaf.actions.end());
            auto ids = torch::tensor(moves,torch::kInt64).unsqueeze(0);
            auto ref = model.forward(obs.unsqueeze(0),ids,torch::full({1},ids.size(1),ids.options()));
            for (auto field : {&ModelOutput::logits,&ModelOutput::v})
                CHECK(torch::allclose((out.*field)[0][0],(ref.*field)[0][-1],1e-4,1e-5));
        };
        std::array one{5};
        std::array two{5,6};
        std::array<int64_t,1> start{5};
        std::array<int64_t,2> chain{5,6};
        {
            auto h = miss(fifth,EncoderUse::Segment);
            check(fifth,{root,{},{},5},h);
            check(fifth,{root,one,start,6},h);
        }
        check(tenth,{root,{},{},10},miss(tenth,EncoderUse::Segment));
        CHECK(cache.stats().evictions == 1);
        check(fifth,{root,two,chain,11},miss(fifth,EncoderUse::Segment));
        CHECK(cache.stats().evictions == 2);
        CHECK(cache.lookup(0,std::make_shared<EncoderInput>(initial),EncoderUse::RealPrefix).defined());
        CHECK(arena.stats().encoder.samples == 4);
        arena.release(root);
        cache.end_move(0);
        CHECK(cache.stats().live == 0);
    }
}

}  // namespace
}  // namespace xiaqi
