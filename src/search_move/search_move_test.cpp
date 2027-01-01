#include "search_move/search_move.h"
#include "game_replay/game_replay.h"
#include "go_observation/root_observation.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace xiaqi {
namespace {

SearchPrediction pass_prediction(float value = 0) {
    SearchPrediction prediction{kBoard9, value};
    prediction.priors[kBoard9.pass()] = 1;
    return prediction;
}

TEST_CASE("search uses each board's corner and pass and rejects a mismatched policy or tree") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        GoEnv game({size});
        std::mt19937_64 rng(1);
        const auto initial = rng;
        RootEvaluator wrong = [=](const torch::Tensor&) {
            SearchPrediction p{n == 9 ? BoardSize{13} : kBoard9};
            p.priors[0] = 1;
            return RootEvaluation{p, [p](auto) { return p; }};
        };
        CHECK_THROWS_AS(search_and_play(game, wrong, SearchLimits{1,1}), std::invalid_argument);
        CHECK_THROWS_AS(search_and_play(game, wrong, SelfPlaySearchOptions{}, rng), std::invalid_argument);
        if (n != 9) {
            SearchTree tree(kBoard9, std::array{81}, pass_prediction(), {1, 1});
            CHECK_THROWS_AS(finish_search_move(game, tree, 0, rng), std::invalid_argument);
        }
        CHECK(rng == initial);
        CHECK(game.move_count() == 0);

        for (int action : {n*n-1, n*n, n*n}) {
            RootEvaluator evaluate = [=](const torch::Tensor& obs) {
                REQUIRE(obs.sizes().vec() == std::vector<int64_t>{18,n,n});
                SearchPrediction p{size};
                p.priors[action] = 1;
                return RootEvaluation{p, [p](auto) { return p; }};
            };
            auto result = search_and_play(game, evaluate, SearchLimits{1,1});
            REQUIRE(result);
            CHECK(result->move == RecordedMove{action, {{action, 1}}});
        }
        REQUIRE(game.result());
        CHECK(game.result()->reason == EndReason::TwoPasses);
        CHECK(game.board().back() == Player::Black);
    }
}

TEST_CASE("two searched passes rebuild fresh roots and replay from the exact recorded visits") {
    GoEnv env({kBoard9});
    std::weak_ptr<Player> previous_context;
    std::vector<Player> roots, leaves;
    const RootEvaluator evaluate = [&](const torch::Tensor& observation) {
        CHECK(previous_context.expired());
        REQUIRE(observation.sizes().vec() == std::vector<std::int64_t>{18, 9, 9});
        CHECK(observation.is_cpu());
        CHECK(observation.scalar_type() == torch::kFloat32);
        const bool black = observation[16][0][0].item<float>() == 1;
        CHECK(observation[17][0][0].item<float>() == (black ? 0 : 1));
        auto context = std::make_shared<Player>(black ? Player::Black : Player::White);
        previous_context = context;
        roots.push_back(*context);
        return RootEvaluation{pass_prediction(black ? 0.25f : -0.5f), [&, context](std::span<const ActionId> prefix) {
            REQUIRE(prefix.size() == 1);
            CHECK(prefix.front() == kBoard9.pass());
            leaves.push_back(*context);
            return pass_prediction(1);
        }};
    };

    std::vector<RecordedMove> moves;
    for (const Player player : {Player::Black, Player::White}) {
        const auto result = search_and_play(env, evaluate, {.budget = 1, .max_depth = 1});
        REQUIRE(result);
        CHECK(result->budget == 1);
        CHECK(result->root_player == player);
        CHECK(result->root_value == (player == Player::Black ? 0.25f : -0.5f));
        CHECK(previous_context.expired());
        moves.push_back(result->move);
    }
    CHECK_FALSE(search_and_play(env, evaluate, {.budget = 1, .max_depth = 1}));
    CHECK(std::ranges::equal(roots, std::array{Player::Black, Player::White}));
    CHECK(std::ranges::equal(leaves, std::array{Player::Black}));
    const auto text = serialize_record_text(kBoard9, moves);
    CHECK(text == "81 81:1\n81 81:1");
    const auto game = replay_game({.game_id = 1, .rules = {kBoard9}, .move_count = 2, .black_result = -1, .record_text = text});
    CHECK(game.result().reason == EndReason::TwoPasses);
    CHECK(game.result().black_margin == -7);
    CHECK(std::ranges::equal(moves, game.moves()));
}

TEST_CASE("a real root records all positive legal counts in action order before playing") {
    GoEnv env({kBoard9});
    for (ActionId action : {9, 0, kBoard9.pass(), 2, kBoard9.pass(), 10, 1}) {
        REQUIRE(env.play(action));
    }
    REQUIRE_FALSE(env.is_legal(0));
    REQUIRE_FALSE(env.is_legal(1));
    const RootEvaluator evaluate = [](const torch::Tensor& observation) {
        CHECK(observation[1][0][1].item<float>() == 1);  // 待白实走，B1 是黑子。
        SearchPrediction prediction{kBoard9};
        prediction.priors[0] = 100;
        prediction.priors[1] = 100;
        prediction.priors[40] = prediction.priors[kBoard9.pass()] = 1;
        return RootEvaluation{prediction, [](std::span<const ActionId>) { return pass_prediction(); }};
    };
    const auto result = search_and_play(env, evaluate, {.budget = 2, .max_depth = 1});
    REQUIRE(result);
    CHECK(result->move == RecordedMove{40, {{40, 1}, {kBoard9.pass(), 1}}});
    CHECK(env.board()[40] == Player::White);
    CHECK(env.move_count() == 8);
}

TEST_CASE("one root and one evaluated leaf deliver the full depth-one budget") {
    GoEnv env({kBoard9});
    int roots = 0, leaves = 0;
    const RootEvaluator evaluate = [&](const torch::Tensor&) {
        ++roots;
        return RootEvaluation{pass_prediction(), [&](std::span<const ActionId>) {
            ++leaves;
            return pass_prediction();
        }};
    };
    const auto result = search_and_play(env, evaluate, {.budget = 600, .max_depth = 1});
    REQUIRE(result);
    CHECK(roots == 1);
    CHECK(leaves == 1);
    CHECK(result->move == RecordedMove{kBoard9.pass(), {{kBoard9.pass(), 600}}});
}

TEST_CASE("legal endings at depths six and seven reverse the thirteen-visit root decision") {
    const std::array<std::vector<int>,2> lines{{{0,1,kBoard9.pass(),9,kBoard9.pass(),kBoard9.pass()}, {80,kBoard9.pass(),79,kBoard9.pass(),78,kBoard9.pass(),kBoard9.pass()}}};
    std::vector<torch::Tensor> boundaries;
    for (size_t i = 0; i < lines.size(); ++i) {
        GoEnv env({kBoard9});
        for (auto a : lines[i]) {
            REQUIRE(env.play(a));
            if (env.move_count() == 5) boundaries.push_back(root_observation(env));
        }
        REQUIRE(env.result()->reason == EndReason::TwoPasses);
        CHECK(env.result()->black_margin == (i == 0 ? -88 : 74));
    }
    for (int depth : {5,10,0}) {
        GoEnv real({kBoard9});
        int segments = 0;
        RootEvaluator evaluate = [&](const torch::Tensor& obs) -> RootEvaluation {
            for (size_t i = 0; i < boundaries.size(); ++i) {
                if (!torch::equal(obs,boundaries[i])) continue;
                ++segments;
                auto predict = [&](int a) { SearchPrediction p{kBoard9}; p.priors[a] = 1; return p; };
                return {predict(lines[i][5]), [&,i,predict](std::span<const int> suffix) {
                    REQUIRE(i == 1);
                    REQUIRE(suffix.size() == 1);
                    CHECK(suffix[0] == kBoard9.pass());
                    return predict(lines[i][6]);
                }};
            }
            REQUIRE(torch::equal(obs,root_observation(real)));
            SearchPrediction root{kBoard9};
            root.priors[0] = root.priors[80] = .5;
            return {root,[&](std::span<const int> prefix) {
                const auto& line = lines[prefix.front() == 0 ? 0 : 1];
                REQUIRE(std::ranges::equal(prefix,std::span(line).first(prefix.size())));
                SearchPrediction p{kBoard9};
                p.priors[line.at(prefix.size())] = 1;
                return p;
            }};
        };
        auto result = search_and_play(real,evaluate,{13,depth},5);
        REQUIRE(result);
        CHECK(real.move_count() == 1);
        CHECK(segments == 2);
        if (depth == 5) {
            CHECK(result->move == RecordedMove{0,{{0,7},{80,6}}});
        } else {
            CHECK(result->move == RecordedMove{80,{{0,6},{80,7}}});
        }
    }
}

TEST_CASE("default search re-encodes after five and ten moves and backs up depth thirteen into one real root") {
    // 左路十子均分后双停，白胜。右路白一直停一手，黑连下六子后双停，黑胜。
    const std::array<std::vector<int>,2> lines{{
        {0,80,1,79,2,78,3,77,4,76,kBoard9.pass(),kBoard9.pass()},
        {80,kBoard9.pass(),79,kBoard9.pass(),78,kBoard9.pass(),77,kBoard9.pass(),76,kBoard9.pass(),75,kBoard9.pass(),kBoard9.pass()}
    }};
    std::array<std::vector<torch::Tensor>,2> observations;
    for (size_t i = 0; i < lines.size(); ++i) {
        GoEnv branch({kBoard9});
        for (int action : lines[i]) {
            REQUIRE(branch.play(action));
            observations[i].push_back(root_observation(branch));
        }
        REQUIRE(branch.result());
        CHECK(branch.result()->black_result == (i == 0 ? -1 : 1));
    }
    for (int limit : {10,0}) {
        GoEnv game({kBoard9});
        std::vector<int> anchors, decoded;
        auto next = [&](size_t i, size_t depth) {
            SearchPrediction p{kBoard9};
            p.priors[lines[i].at(depth)] = 1;
            return p;
        };
        RootEvaluator evaluate = [&](const torch::Tensor& obs) -> RootEvaluation {
            if (torch::equal(obs,root_observation(game))) {
                anchors.push_back(0);
                SearchPrediction p{kBoard9};
                p.priors[0] = p.priors[80] = .5f;
                return {p,[&](std::span<const int> actions) {
                    REQUIRE(actions.size() < 5);
                    return next(actions.front() == 0 ? 0 : 1,actions.size());
                }};
            }
            for (size_t i = 0; i < lines.size(); ++i) {
                for (int depth : {5,10}) {
                    if (!torch::equal(obs,observations[i][depth-1])) continue;
                    anchors.push_back(depth);
                    return {next(i,depth),[&,i,depth](std::span<const int> actions) {
                        REQUIRE_FALSE(actions.empty());
                        REQUIRE(actions.size() < 5);
                        CHECK(std::ranges::equal(actions,std::span(lines[i]).subspan(depth,actions.size())));
                        decoded.push_back(depth + int(actions.size()));
                        return next(i,depth+actions.size());
                    }};
                }
            }
            throw std::logic_error("unexpected segment observation");
        };
        auto result = limit ? search_and_play(game,evaluate,{25,limit}) : search_and_play(game,evaluate,{.budget=25});
        REQUIRE(result);
        CHECK(anchors == std::vector<int>{0,5,5,10,10});
        REQUIRE(game.move_count() == 1);
        if (limit) {
            CHECK(std::ranges::max(decoded) == 9);
            CHECK(result->move == RecordedMove{0,{{0,13},{80,12}}});
        } else {
            CHECK(std::ranges::max(decoded) == 12);
            CHECK(result->move == RecordedMove{80,{{0,12},{80,13}}});
        }
    }
}

TEST_CASE("periodic re-encoding follows arbitrary segment lengths and stops on rule terminals") {
    GoEnv game({.board_size = kBoard9, .max_moves=21});
    LeafReplay replay;
    std::vector<int> prefix;
    for (int d = 1; d <= 21; ++d) {
        prefix.push_back(d % 2 ? d/2 : 81-d/2);
        for (int period : {3,5}) {
            auto leaf = replay.evaluate(game,prefix,0,period);
            CHECK(leaf.observation.defined() == (d < 21 && d % period == 0));
            CHECK(leaf.terminal_value.has_value() == (d == 21));
            if (d < 21) CHECK(leaf.anchor_depth == size_t(d/period*period));
        }
    }
    CHECK_THROWS_AS(replay.evaluate(game,prefix,10,5),std::invalid_argument);
}

TEST_CASE("branch replay retains pre-root superko history, last pass and the real move limit") {
    LeafReplay replay;
    for (auto impl : {BoardImpl::Reference,BoardImpl::Fast}) {
        GoEnv game({kBoard9},impl);
        for (auto token : {"A2","A1","J2","J1","A9","A8","C9","C1","B8","B2","pass","G1","pass","H2"}) {
            REQUIRE(game.play(*kBoard9.parse_gtp_vertex(token)));
        }
        std::vector<int> line;
        for (auto token : {"B1","pass","H1","B9","pass","A1","pass","J1"})
            line.push_back(*kBoard9.parse_gtp_vertex(token));
        RuleTiming timing;
        auto leaf = replay.evaluate(game,line,10,5,&timing);
        CHECK(timing.leaf_actions.fast == (impl == BoardImpl::Fast));
        CHECK(timing.leaf_actions.reference == (impl == BoardImpl::Reference));
        CHECK(timing.leaf_plays.fast == (impl == BoardImpl::Fast ? line.size() : 0));
        CHECK(timing.leaf_plays.reference == (impl == BoardImpl::Reference ? line.size() : 0));
        CHECK(std::ranges::find(leaf.legal,*kBoard9.parse_gtp_vertex("A9")) == leaf.legal.end());
        const auto sibling = replay.evaluate(game,std::array{40},10,5);
        CHECK(std::ranges::find(sibling.legal,40) == sibling.legal.end());
        CHECK(game.is_legal(40));
        CHECK(replay.evaluate(game,line,10,5).legal == leaf.legal);
        CHECK(game.move_count() == 14);
    }
    GoEnv passes({kBoard9});
    REQUIRE(passes.play(kBoard9.pass()));
    auto terminal = replay.evaluate(passes,std::array{kBoard9.pass()},10,5).terminal_value;
    REQUIRE(terminal);
    CHECK(*terminal == -1);
    GoEnv limited({.board_size = kBoard9, .komi=0,.max_moves=2});
    REQUIRE(limited.play(0));
    auto draw = replay.evaluate(limited,std::array{80},10,5).terminal_value;
    REQUIRE(draw);
    CHECK(*draw == 0);
    // 同为黑胜，真实目数随贴目改变，搜索只收到白方的负值。
    for (double komi : {78., 51., 7.5}) {
        const auto leaf = replay.evaluate(GoEnv({.board_size = kBoard9, .komi=komi,.max_moves=1}),std::array{0},10,5);
        CHECK(leaf.terminal_value == -1);
    }
}

TEST_CASE("a partially replayed illegal prefix leaves no stones or history in the next leaf") {
    LeafReplay replay;
    for (int n : kBoardSides) {
        const BoardSize size{n};
        GoEnv game({size}, BoardImpl::Fast);
        auto first = replay.evaluate(game,std::array{0},0,1);
        CHECK_THROWS_AS(replay.evaluate(game,std::array{1,1},0,1),std::logic_error);
        auto retry = replay.evaluate(game,std::array{1},0,1);
        CHECK(game.move_count() == 0);
        GoEnv expected({size});
        REQUIRE(expected.play(1));
        CHECK(retry.legal == expected.legal_actions());
        CHECK(torch::equal(retry.observation,root_observation(expected)));
        REQUIRE(game.play(0));
        CHECK(first.legal == game.legal_actions());
        CHECK(torch::equal(first.observation,root_observation(game)));
        REQUIRE(game.play(1));
        auto advanced = replay.evaluate(game,std::array{2},0,1);
        REQUIRE(game.play(2));
        CHECK(torch::equal(advanced.observation,root_observation(game)));
    }
}

TEST_CASE("configuration and prediction failures leave the real game available for retry") {
    GoEnv env({kBoard9});
    int roots = 0, leaves = 0;
    const RootEvaluator failing = [&](const torch::Tensor&) {
        ++roots;
        return RootEvaluation{pass_prediction(), [&](std::span<const ActionId>) {
            if (++leaves == 2) {
                throw std::runtime_error("leaf evaluation failed");
            }
            SearchPrediction next{kBoard9};
            next.priors[0] = 1;  // 避开双停，让第二次回调确实发生。
            return next;
        }};
    };
    const SearchLimits limits{.budget = 2, .max_depth = 2};
    CHECK_THROWS_AS(search_and_play(env, {}, limits), std::invalid_argument);
    CHECK_THROWS_AS(search_and_play(env, failing, {0, 1}), std::invalid_argument);
    CHECK(roots == 0);
    CHECK_THROWS_AS(search_and_play(env, failing, limits), std::runtime_error);
    CHECK(leaves == 2);
    CHECK(env.move_count() == 0);
    CHECK(env.to_play() == Player::Black);
    CHECK(env.board_history().size() == 1);
    REQUIRE(search_and_play(env, failing, limits));
    CHECK(env.move_count() == 1);
    CHECK(env.to_play() == Player::White);
}

}  // namespace
}  // namespace xiaqi
