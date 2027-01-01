#include "mcts/search_tree.h"
#include "go_env/go_env.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace xiaqi {
namespace {

SearchPrediction single_prior(ActionId action, float value = 0) {
    SearchPrediction prediction{kBoard9, value};
    prediction.priors[action] = 1;
    return prediction;
}

TEST_CASE("ranked root preserves every selected branch, tie and backup after mixing noise") {
    for (const auto side : kBoardSides) {
        BoardSize size{side};
        std::vector<ActionId> legal(size.action_count());
        std::iota(legal.rbegin(),legal.rend(),0);  // 输入顺序与同分裁决的顺序相反。
        for (int scenario : {0,1,2,3}) {
            CAPTURE(side,scenario);
            SearchPrediction root(size,.625f);
            for (auto id : legal) {
                root.priors[id] = scenario == 0 ? 1.f : scenario == 1 ? (id%11)/11.f :
                    scenario == 2 ? (id == 0 ? 1.f : std::numeric_limits<float>::min()) : (id%3 == 0);
            }
            SearchTree full(size,legal,root,{600});
            SearchTree ranked(size,legal,root,{600},MctsSelection::RankedRoot);
            std::mt19937_64 a(47), b(47);
            const double fraction = scenario == 1 ? .25 : 0;
            full.mix_root_noise(fraction,10,a);
            ranked.mix_root_noise(fraction,10,b);
            CHECK(a == b);
            for (int i=0; i<600; ++i) {
                CAPTURE(i);
                auto left = full.next_leaf(), right = ranked.next_leaf();
                REQUIRE(left);
                REQUIRE(right);
                REQUIRE(*left == *right);
                if (scenario == 0 && !i) CHECK(left->front() == 0);
                if (i == 0) {
                    CHECK_THROWS_AS(ranked.complete_leaf(right,root,{}),std::invalid_argument);
                    CHECK(ranked.completed_simulations() == 0);
                }
                SearchPrediction prediction = root;
                prediction.value = float(i%9-4)/4;
                full.complete_leaf(left,prediction,legal);
                ranked.complete_leaf(right,prediction,legal);
                REQUIRE(full.search_value() == ranked.search_value());
                const auto x = full.root_edges(), y = ranked.root_edges();
                REQUIRE(std::ranges::equal(x,y,[](const auto& u, const auto& v) {
                    return u.action == v.action && u.prior == v.prior && u.visits == v.visits && u.mean_value == v.mean_value;
                }));
            }
            CHECK_FALSE(ranked.next_leaf());
            CHECK(std::ranges::equal(ranked.backup_depths(),full.backup_depths()));
        }
    }
}

TEST_CASE("ranked root preserves uniform fallback and cached terminal backups") {
    const std::array legal{kBoard9.pass(),5,3};
    SearchTree full(kBoard9,legal,single_prior(1),{600});
    SearchTree ranked(kBoard9,legal,single_prior(1),{600},MctsSelection::RankedRoot);
    while (auto l = full.next_leaf()) {
        auto r = ranked.next_leaf();
        REQUIRE(r);
        REQUIRE(*l == *r);
        full.complete_terminal(l,0);
        ranked.complete_terminal(r,0);
    }
    CHECK_FALSE(ranked.next_leaf());
    for (auto edge : ranked.root_edges()) CHECK(edge.visits == 200);
    SearchTree one(kBoard9,std::array{kBoard9.pass()},single_prior(kBoard9.pass()),{600,1},MctsSelection::RankedRoot);
    auto leaf = one.next_leaf();
    one.complete_leaf(leaf,single_prior(0,-1),std::array{0});
    CHECK_FALSE(one.next_leaf());
    CHECK(one.completed_simulations() == 600);
    CHECK(one.search_value() == 1);
}

TEST_CASE("three simulations select A, B, BB and back up in the parent's perspective") {
    SearchPrediction root{kBoard9, -0.25f};
    root.priors[0] = 0.6f;
    root.priors[1] = 0.4f;
    SearchTree tree(kBoard9, std::array{kBoard9.pass(), 1, 0}, root, {.budget = 3, .max_depth = 2});
    const auto initial = tree.root_edges();
    CHECK(tree.completed_simulations() == 0);
    CHECK(tree.root_value() == -0.25f);

    auto request = tree.next_leaf();
    REQUIRE(request);
    CHECK(*request == std::vector<ActionId>{0});
    tree.complete_leaf(request, single_prior(1, 0.6f), std::array{1});
    CHECK(tree.root_edges()[0].mean_value == Catch::Approx(-0.6));

    request = tree.next_leaf();
    REQUIRE(request);
    CHECK(*request == std::vector<ActionId>{1});
    tree.complete_leaf(request, single_prior(1, 0), std::array{1});
    request = tree.next_leaf();
    REQUIRE(request);
    CHECK(*request == std::vector<ActionId>{1, 1});
    tree.complete_leaf(request, single_prior(kBoard9.pass(), 0.8f), std::array{kBoard9.pass()});

    CHECK_FALSE(tree.next_leaf());
    const auto edges = tree.root_edges();
    REQUIRE(edges.size() == 3);
    CHECK(edges[0].action == 0);
    CHECK(edges[0].visits == 1);
    CHECK(edges[0].mean_value == Catch::Approx(-0.6));
    CHECK(edges[1].action == 1);
    CHECK(edges[1].visits == 2);
    CHECK(edges[1].mean_value == Catch::Approx(0.4));
    CHECK(edges[2].action == kBoard9.pass());
    CHECK(edges[2].visits == 0);
    CHECK(tree.completed_simulations() == 3);
    CHECK(tree.search_value() == Catch::Approx((-.6f+.8f)/3));
    const auto chosen = tree.visited_action(0);
    CHECK(chosen.child_value == .6f);
    CHECK_FALSE(chosen.terminal);
    CHECK(chosen.edge.mean_value == Catch::Approx(-.6));
    CHECK(tree.visited_action(1).child_value == 0);
    CHECK_THROWS_AS(tree.visited_action(kBoard9.pass()), std::invalid_argument);
    CHECK(initial[1].visits == 0);
}

TEST_CASE("PUCT's logarithmic exploration bonus breaks a close second selection") {
    SearchPrediction equal{kBoard9};
    equal.priors[9] = equal.priors[4] = 1;
    // 在 N_s=1、两边 P=0.5 时，未访问边的探索优势为 c/4，FPU 补回已访问价值的 1/4，临界值为 c/3。
    for (const float advantage : {0.41669f, 0.41671f}) {
        SearchTree tree(kBoard9, std::array{9, 4}, equal, {.budget = 2, .max_depth = 1});
        const auto first = tree.next_leaf();
        REQUIRE(first);
        REQUIRE(first->front() == 4);
        tree.complete_leaf(first, single_prior(kBoard9.pass(), -advantage), std::array{kBoard9.pass()});
        const auto second = tree.next_leaf();
        if (advantage < 0.41670f) {
            REQUIRE(second);
            CHECK(second->front() == 9);
        } else {
            CHECK_FALSE(second);
            CHECK(tree.root_edges()[0].visits == 2);
        }
    }
}

TEST_CASE("root masks occupied and superko actions and normalizes only legal mass") {
    GoEnv env({kBoard9});
    for (ActionId action : {9, 0, kBoard9.pass(), 2, kBoard9.pass(), 10, 1}) {
        REQUIRE(env.play(action));
    }
    REQUIRE_FALSE(env.is_legal(0));  // A1 立即回提。
    REQUIRE_FALSE(env.is_legal(1));  // B1 已占用。
    const auto legal = env.legal_actions();
    SearchPrediction prediction{kBoard9};
    prediction.priors[0] = 100;
    prediction.priors[1] = 99;
    prediction.priors[kBoard9.pass()] = 3;
    prediction.priors[40] = 1;
    SECTION("remaining weights keep their ratio") {
        SearchTree tree(kBoard9, legal, prediction, {.budget = 2, .max_depth = 2});
        const auto edges = tree.root_edges();
        REQUIRE(edges.size() == legal.size());
        double sum = 0;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            CHECK(edges[i].action == legal[i]);
            CHECK(edges[i].visits == 0);
            sum += edges[i].prior;
            if (edges[i].action == kBoard9.pass()) { CHECK(edges[i].prior == 0.75); }
        }
        CHECK(sum == 1);
        const auto first = tree.next_leaf();
        REQUIRE(first);
        REQUIRE(first->front() == kBoard9.pass());
        tree.complete_leaf(first, single_prior(0), std::array{0});
        const auto second = tree.next_leaf();
        REQUIRE(second);
        CHECK(*second == std::vector<ActionId>{kBoard9.pass(), 0});
    }
    SECTION("all positive mass masked gives uniform legal priors") {
        SearchTree tree(kBoard9, legal, single_prior(0), {.budget = 1, .max_depth = 1});
        for (const auto& edge : tree.root_edges()) {
            CHECK(edge.prior == Catch::Approx(1.0 / legal.size()));
        }
    }
}

TEST_CASE("depth one caches one leaf and completes exactly six hundred root backups") {
    SearchTree tree(kBoard9, std::array{kBoard9.pass()}, single_prior(kBoard9.pass(), -1), {.budget = 600, .max_depth = 1});
    int evaluations = 0;
    while (auto request = tree.next_leaf()) {
        ++evaluations;
        REQUIRE(*request == std::vector<ActionId>{kBoard9.pass()});
        tree.complete_leaf(request, single_prior(0, 0.75f), std::array{0});
    }
    CHECK(evaluations == 1);
    CHECK(tree.completed_simulations() == 600);
    CHECK(tree.root_edges().front().visits == 600);
    CHECK(tree.root_edges().front().mean_value == -0.75);
    CHECK_FALSE(tree.next_leaf());
}

TEST_CASE("noise mixes once on normalized real-root edges and terminal visits retain their perspective") {
    SearchPrediction p{kBoard9};
    p.priors[0] = 80;
    p.priors[1] = 3;
    p.priors[kBoard9.pass()] = 1;
    std::mt19937_64 rng(89), reference(89);
    std::gamma_distribution<double> gamma(5);
    double first = gamma(reference), second = gamma(reference);
    SearchTree tree(kBoard9, std::array{kBoard9.pass(),1},p,{8,10});
    RootPolicy policy;
    tree.mix_root_noise(.25,10,rng,&policy);
    REQUIRE(policy.noise);
    CHECK(policy.model[1] == .75);
    CHECK((*policy.noise)[1] == Catch::Approx(first/(first+second)));
    auto edges = tree.root_edges();
    REQUIRE(edges.size() == 2);
    CHECK(edges[0].prior == Catch::Approx(.75*.75 + .25*first/(first+second)));
    CHECK(rng == reference);
    CHECK_THROWS(tree.mix_root_noise(.25,10,rng));
    CHECK_THROWS(tree.search_value());
    while (auto request = tree.next_leaf()) {
        if (request->size() == 1)
            tree.complete_leaf(request,single_prior(40),std::array{40});
        else {
            REQUIRE(request->size() == 2);
            CHECK(request->back() == 40);
            tree.complete_terminal(request, 1);
        }
    }
    CHECK(tree.backup_depths()[2] > 0);
    CHECK(tree.search_value() == Catch::Approx(tree.backup_depths()[2]/8.));
    CHECK(tree.root_edges()[0].prior == edges[0].prior);
}

TEST_CASE("a terminal root action is exact and a sole candidate has no noise sample") {
    SearchTree tree(kBoard9, std::array{kBoard9.pass()},single_prior(kBoard9.pass()),{4,0});
    std::mt19937_64 rng(1), before = rng;
    RootPolicy policy;
    tree.mix_root_noise(.25,10,rng,&policy);
    CHECK_FALSE(policy.noise);
    CHECK(rng == before);
    tree.complete_terminal(tree.next_leaf(), 1);
    CHECK_FALSE(tree.next_leaf());
    auto action = tree.visited_action(kBoard9.pass());
    CHECK(action.terminal);
    CHECK(action.child_value == 1);
    CHECK(action.edge.mean_value == -1);
    CHECK(action.edge.visits == 4);
}

TEST_CASE("only the pending request can be completed and invalid predictions can be retried") {
    const auto policy = single_prior(kBoard9.pass());
    const SearchLimits limits{.budget = 2, .max_depth = 2};
    SearchTree tree(kBoard9, std::array{kBoard9.pass()}, policy, limits);
    SearchTree other(kBoard9, std::array{kBoard9.pass()}, policy, limits);
    const auto first = tree.next_leaf();
    const auto unrelated = other.next_leaf();
    REQUIRE(first);
    REQUIRE(unrelated);
    CHECK(*first == *unrelated);
    CHECK_THROWS_AS(tree.next_leaf(), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf(unrelated, policy, std::array{kBoard9.pass()}), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf({}, policy, std::array{kBoard9.pass()}), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf(first, SearchPrediction{kBoard9}, std::array{kBoard9.pass()}), std::invalid_argument);
    CHECK(tree.completed_simulations() == 0);
    tree.complete_leaf(first, policy, std::array{kBoard9.pass()});
    const auto second = tree.next_leaf();
    REQUIRE(second);
    CHECK_THROWS_AS(tree.complete_leaf(first, policy, std::array{kBoard9.pass()}), std::logic_error);
    auto invalid = policy;
    invalid.priors[7] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(tree.complete_leaf(second, invalid, std::array{kBoard9.pass()}), std::invalid_argument);
    CHECK(tree.root_edges().front().visits == 1);
    tree.complete_leaf(second, policy, std::array{kBoard9.pass()});
    CHECK_THROWS_AS(tree.complete_leaf(second, policy, std::array{kBoard9.pass()}), std::logic_error);
    CHECK(tree.completed_simulations() == 2);
    CHECK(other.completed_simulations() == 0);
}

TEST_CASE("each tree validates action width before consuming the pending leaf") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        SearchPrediction p{size, .5f};
        p.priors[size.pass()] = 1;
        p.priors[size.points()-1] = 3;
        const std::array legal{size.pass(), size.points()-1};
        SearchTree tree(size, legal, p, {1, 1});
        RootPolicy policy;
        std::mt19937_64 rng(1);
        tree.mix_root_noise(.1, 10, rng, &policy);
        REQUIRE(policy.model.size() == n*n+1);
        REQUIRE(policy.noise);
        REQUIRE(policy.noise->size() == n*n+1);
        CHECK(policy.model.back() == .25);
        const auto leaf = tree.next_leaf();
        REQUIRE(leaf);
        CHECK(leaf->front() == n*n-1);
        auto bad = p;
        bad.priors.pop_back();
        CHECK_THROWS_AS(tree.complete_leaf(leaf, bad, legal), std::invalid_argument);
        CHECK_THROWS_AS(tree.complete_leaf(leaf, p, std::array{n*n+1}), std::invalid_argument);
        CHECK(tree.completed_simulations() == 0);
        tree.complete_leaf(leaf, p, legal);
        CHECK(tree.search_value() == -.5);
    }
}

TEST_CASE("root construction rejects invalid action sets, limits and predictions") {
    const std::array actions{kBoard9.pass()};
    auto prediction = single_prior(kBoard9.pass());
    const SearchLimits limits{1, 1};
    CHECK_THROWS_AS(SearchTree(kBoard9, {}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(kBoard9, std::array{0, 0}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(kBoard9, std::array{-1}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(kBoard9, std::array{kBoard9.action_count()}, prediction, limits), std::invalid_argument);
    for (const auto bad : {SearchLimits{0, 1}, SearchLimits{-1, 1}, SearchLimits{1, -1}}) {
        CHECK_THROWS_AS(SearchTree(kBoard9, actions, prediction, bad), std::invalid_argument);
    }
    for (float bad : {-1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        prediction.priors[0] = bad;  // 根掩码之外的权重也须有效。
        CHECK_THROWS_AS(SearchTree(kBoard9, actions, prediction, limits), std::invalid_argument);
    }
    prediction = single_prior(kBoard9.pass());
    for (float bad : {-1.01f, 1.01f, std::numeric_limits<float>::quiet_NaN()}) {
        prediction.value = bad;
        CHECK_THROWS_AS(SearchTree(kBoard9, actions, prediction, limits), std::invalid_argument);
    }
    CHECK_THROWS_AS(SearchTree(kBoard9, actions, SearchPrediction{kBoard9}, limits), std::invalid_argument);
}

TEST_CASE("a deep draw is cached and invalid terminal results leave the request pending") {
    SearchTree tree(kBoard9, std::array{0}, single_prior(0), {7,0});
    for (int depth = 1; depth <= 5; ++depth) {
        auto request = tree.next_leaf();
        REQUIRE(request->size() == depth);
        tree.complete_leaf(request, single_prior(depth, depth % 2 ? -.5f : .5f), std::array{depth});
        CHECK(tree.search_value() == .5);
    }
    auto request = tree.next_leaf();
    for (int invalid : {-2, 2}) {
        CHECK_THROWS_AS(tree.complete_terminal(request, invalid), std::invalid_argument);
        CHECK(tree.completed_simulations() == 5);
    }
    tree.complete_terminal(request, 0);
    REQUIRE_FALSE(tree.next_leaf());
    CHECK(tree.backup_depths()[6] == 2);
    CHECK(tree.search_value() == Catch::Approx(2.5/7));
}

TEST_CASE("internal unvisited siblings keep zero urgency even when the network predicts a large lead") {
    SearchTree tree(kBoard9, std::array{kBoard9.pass()},single_prior(kBoard9.pass()),{3,2});
    auto child = single_prior(0,1);
    child.priors[1] = 1;
    tree.complete_leaf(tree.next_leaf(),child,std::array{0,1});
    auto first = tree.next_leaf();
    REQUIRE(first->back() == 0);
    tree.complete_leaf(first,single_prior(kBoard9.pass(),-.5f),std::array{kBoard9.pass()});
    CHECK_FALSE(tree.next_leaf());  // .5 > c/4，已访问子边再次回传。
    CHECK(tree.completed_simulations() == 3);
}

}  // namespace
}  // namespace xiaqi
