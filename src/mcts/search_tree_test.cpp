#include "mcts/search_tree.h"
#include "go_env/go_env.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <limits>
#include <stdexcept>

namespace xiaqi {
namespace {

SearchPrediction single_prior(ActionId action, float value = 0) {
    SearchPrediction prediction{.value = value};
    prediction.priors[action] = 1;
    return prediction;
}

TEST_CASE("three simulations select A, B, BB and back up in the parent's perspective") {
    SearchPrediction root{.value = -0.25f};
    root.priors[0] = 0.6f;
    root.priors[1] = 0.4f;
    SearchTree tree(std::array{kPass, 1, 0}, root, {.budget = 3, .max_depth = 2});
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
    tree.complete_leaf(request, single_prior(kPass, 0.8f), std::array{kPass});

    CHECK_FALSE(tree.next_leaf());
    const auto edges = tree.root_edges();
    REQUIRE(edges.size() == 3);
    CHECK(edges[0].action == 0);
    CHECK(edges[0].visits == 1);
    CHECK(edges[0].mean_value == Catch::Approx(-0.6));
    CHECK(edges[1].action == 1);
    CHECK(edges[1].visits == 2);
    CHECK(edges[1].mean_value == Catch::Approx(0.4));
    CHECK(edges[2].action == kPass);
    CHECK(edges[2].visits == 0);
    CHECK(tree.completed_simulations() == 3);
    CHECK(tree.search_value() == Catch::Approx((-.6f+.8f)/3));
    const auto chosen = tree.visited_action(0);
    CHECK(chosen.child_value == .6f);
    CHECK_FALSE(chosen.terminal);
    CHECK(chosen.edge.mean_value == Catch::Approx(-.6));
    CHECK(tree.visited_action(1).child_value == 0);
    CHECK_THROWS_AS(tree.visited_action(kPass), std::invalid_argument);
    CHECK(initial[1].visits == 0);
}

TEST_CASE("PUCT's logarithmic exploration bonus breaks a close second selection") {
    SearchPrediction equal;
    equal.priors[9] = equal.priors[4] = 1;
    // 在 N_s=1、两边 P=0.5 时，未访问边的探索优势为 c/4，FPU 补回已访问价值的 1/4，临界值为 c/3。
    for (const float advantage : {0.41669f, 0.41671f}) {
        SearchTree tree(std::array{9, 4}, equal, {.budget = 2, .max_depth = 1});
        const auto first = tree.next_leaf();
        REQUIRE(first);
        REQUIRE(first->front() == 4);
        tree.complete_leaf(first, single_prior(kPass, -advantage), std::array{kPass});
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
    GoEnv env;
    for (ActionId action : {9, 0, kPass, 2, kPass, 10, 1}) {
        REQUIRE(env.play(action));
    }
    REQUIRE_FALSE(env.is_legal(0));  // A1 立即回提。
    REQUIRE_FALSE(env.is_legal(1));  // B1 已占用。
    const auto legal = env.legal_actions();
    SearchPrediction prediction;
    prediction.priors[0] = 100;
    prediction.priors[1] = 99;
    prediction.priors[kPass] = 3;
    prediction.priors[40] = 1;
    SECTION("remaining weights keep their ratio") {
        SearchTree tree(legal, prediction, {.budget = 2, .max_depth = 2});
        const auto edges = tree.root_edges();
        REQUIRE(edges.size() == legal.size());
        double sum = 0;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            CHECK(edges[i].action == legal[i]);
            CHECK(edges[i].visits == 0);
            sum += edges[i].prior;
            if (edges[i].action == kPass) { CHECK(edges[i].prior == 0.75); }
        }
        CHECK(sum == 1);
        const auto first = tree.next_leaf();
        REQUIRE(first);
        REQUIRE(first->front() == kPass);
        tree.complete_leaf(first, single_prior(0), std::array{0});
        const auto second = tree.next_leaf();
        REQUIRE(second);
        CHECK(*second == std::vector<ActionId>{kPass, 0});
    }
    SECTION("all positive mass masked gives uniform legal priors") {
        SearchTree tree(legal, single_prior(0), {.budget = 1, .max_depth = 1});
        for (const auto& edge : tree.root_edges()) {
            CHECK(edge.prior == Catch::Approx(1.0 / legal.size()));
        }
    }
}

TEST_CASE("depth one caches one leaf and completes exactly six hundred root backups") {
    SearchTree tree(std::array{kPass}, single_prior(kPass, -1), {.budget = 600, .max_depth = 1});
    int evaluations = 0;
    while (auto request = tree.next_leaf()) {
        ++evaluations;
        REQUIRE(*request == std::vector<ActionId>{kPass});
        tree.complete_leaf(request, single_prior(0, 0.75f), std::array{0});
    }
    CHECK(evaluations == 1);
    CHECK(tree.completed_simulations() == 600);
    CHECK(tree.root_edges().front().visits == 600);
    CHECK(tree.root_edges().front().mean_value == -0.75);
    CHECK_FALSE(tree.next_leaf());
}

TEST_CASE("noise mixes once on normalized real-root edges and terminal visits retain their perspective") {
    SearchPrediction p;
    p.priors[0] = 80;
    p.priors[1] = 3;
    p.priors[kPass] = 1;
    std::mt19937_64 rng(89), reference(89);
    std::gamma_distribution<double> gamma(5);
    double first = gamma(reference), second = gamma(reference);
    SearchTree tree(std::array{kPass,1},p,{8,10});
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
            tree.complete_terminal(request,{1,7});
        }
    }
    CHECK(tree.backup_depths()[2] > 0);
    CHECK(tree.search_value() == Catch::Approx(tree.backup_depths()[2]/8.));
    CHECK(tree.root_edges()[0].prior == edges[0].prior);
}

TEST_CASE("a terminal root action is exact and a sole candidate has no noise sample") {
    SearchTree tree(std::array{kPass},single_prior(kPass),{4,0});
    std::mt19937_64 rng(1), before = rng;
    RootPolicy policy;
    tree.mix_root_noise(.25,10,rng,&policy);
    CHECK_FALSE(policy.noise);
    CHECK(rng == before);
    tree.complete_terminal(tree.next_leaf(),{1,7});
    CHECK_FALSE(tree.next_leaf());
    auto action = tree.visited_action(kPass);
    CHECK(action.terminal);
    CHECK(action.child_value == 1);
    CHECK(action.edge.mean_value == -1);
    CHECK(action.edge.visits == 4);
}

TEST_CASE("only the pending request can be completed and invalid predictions can be retried") {
    const auto policy = single_prior(kPass);
    const SearchLimits limits{.budget = 2, .max_depth = 2};
    SearchTree tree(std::array{kPass}, policy, limits);
    SearchTree other(std::array{kPass}, policy, limits);
    const auto first = tree.next_leaf();
    const auto unrelated = other.next_leaf();
    REQUIRE(first);
    REQUIRE(unrelated);
    CHECK(*first == *unrelated);
    CHECK_THROWS_AS(tree.next_leaf(), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf(unrelated, policy, std::array{kPass}), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf({}, policy, std::array{kPass}), std::logic_error);
    CHECK_THROWS_AS(tree.complete_leaf(first, {}, std::array{kPass}), std::invalid_argument);
    CHECK(tree.completed_simulations() == 0);
    tree.complete_leaf(first, policy, std::array{kPass});
    const auto second = tree.next_leaf();
    REQUIRE(second);
    CHECK_THROWS_AS(tree.complete_leaf(first, policy, std::array{kPass}), std::logic_error);
    auto invalid = policy;
    invalid.priors[7] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(tree.complete_leaf(second, invalid, std::array{kPass}), std::invalid_argument);
    CHECK(tree.root_edges().front().visits == 1);
    tree.complete_leaf(second, policy, std::array{kPass});
    CHECK_THROWS_AS(tree.complete_leaf(second, policy, std::array{kPass}), std::logic_error);
    CHECK(tree.completed_simulations() == 2);
    CHECK(other.completed_simulations() == 0);
}

TEST_CASE("root construction rejects invalid action sets, limits and predictions") {
    const std::array actions{kPass};
    auto prediction = single_prior(kPass);
    const SearchLimits limits{1, 1};
    CHECK_THROWS_AS(SearchTree({}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(std::array{0, 0}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(std::array{-1}, prediction, limits), std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(std::array{kActionCount}, prediction, limits), std::invalid_argument);
    for (const auto bad : {SearchLimits{0, 1}, SearchLimits{-1, 1}, SearchLimits{1, -1}}) {
        CHECK_THROWS_AS(SearchTree(actions, prediction, bad), std::invalid_argument);
    }
    for (float bad : {-1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        prediction.priors[0] = bad;  // 根掩码之外的权重也须有效。
        CHECK_THROWS_AS(SearchTree(actions, prediction, limits), std::invalid_argument);
    }
    prediction = single_prior(kPass);
    for (float bad : {-1.01f, 1.01f, std::numeric_limits<float>::quiet_NaN()}) {
        prediction.value = bad;
        CHECK_THROWS_AS(SearchTree(actions, prediction, limits), std::invalid_argument);
    }
    CHECK_THROWS_AS(SearchTree(actions, {}, limits), std::invalid_argument);
    prediction = single_prior(kPass);
    prediction.score_stdev = -1;
    CHECK_THROWS_AS(SearchTree(actions,prediction,limits),std::invalid_argument);
    prediction.score_stdev = 0;
    prediction.score_mean = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(SearchTree(actions,prediction,limits),std::invalid_argument);
    CHECK_THROWS_AS(SearchTree(actions,single_prior(kPass),{2,0,-.01}),std::invalid_argument);
}

TEST_CASE("re-encoding at odd depth keeps the real center and the full-path perspective") {
    auto root = single_prior(0);
    root.score_mean = 8;  // 中心为 6。深度 5 换段时白方中心应为 -6。
    SearchTree tree(std::array{0},root,{7,0});
    for (int d = 1; d <= 5; ++d) {
        auto request = tree.next_leaf();
        REQUIRE(request->size() == d);
        auto child = single_prior(d);
        child.score_mean = d % 2 ? -10.5f : 10.5f;
        child.value = d % 2 ? -.5f : .5f;
        tree.complete_leaf(request,child,std::array{d});
        CHECK(tree.search_stats().mean_utility == Catch::Approx(.6));
    }
    auto request = tree.next_leaf();
    CHECK_THROWS_AS(tree.complete_terminal(request,{1,-2}),std::invalid_argument);
    tree.complete_terminal(request,{0,0});
    REQUIRE_FALSE(tree.next_leaf());
    auto result = tree.search_stats();
    CHECK(result.mean_value == Catch::Approx(2.5/7));
    CHECK(result.score_mean == Catch::Approx(52.5/7));
    CHECK(result.mean_utility == Catch::Approx((3+.4*expected_score_utility(0,0,6,9))/7));
}

TEST_CASE("internal unvisited siblings keep zero urgency even when the network predicts a large lead") {
    SearchTree tree(std::array{kPass},single_prior(kPass),{3,2});
    auto child = single_prior(0,1);
    child.priors[1] = 1;
    tree.complete_leaf(tree.next_leaf(),child,std::array{0,1});
    auto first = tree.next_leaf();
    REQUIRE(first->back() == 0);
    tree.complete_leaf(first,single_prior(kPass,-.5f),std::array{kPass});
    CHECK_FALSE(tree.next_leaf());  // .5 > c/4，已访问子边再次回传。
    CHECK(tree.completed_simulations() == 3);
}

TEST_CASE("score utility scales, flips, and exposes a skewed distribution ranking reversal") {
    CHECK(score_center(20,9) == 15.5);
    CHECK(score_center(-20,9) == -15.5);
    CHECK(score_center(4,9) == 3);
    CHECK(expected_score_utility(4.5,0,0,9) == Catch::Approx(.5));
    CHECK(expected_score_utility(-9.5,0,0,19) == Catch::Approx(-.5));
    CHECK(expected_score_utility(1,6,0,9) == Catch::Approx(.07964).margin(.0001));
    CHECK(expected_score_utility(-1,6,0,9) == Catch::Approx(-.07964).margin(.0001));
    CHECK_THROWS(expected_score_utility(1,-1,0,9));
    CHECK_THROWS(score_center(0,0));
    // -7,3,33 各占 .5,.4,.1，均值 1、方差 136。和恒定零相比排序反转。
    auto g = [](double m){return expected_score_utility(m,0,0,9);};
    CHECK(.5*g(-7)+.4*g(3)+.1*g(33) < 0);
    // 对称双峰和退化分布给出相同符号，正态近似保留中心对称性。
    CHECK(.5*g(-20)+.5*g(20) == expected_score_utility(0,20,0,9));
    CHECK(g(74) == expected_score_utility(74,0,0,9));
    // 另一分布具有完全相同的均值和方差，直接期望却为正。
    const double radius = std::sqrt(136.);
    CHECK(.5*g(1-radius)+.5*g(1+radius) > 0);
    CHECK(expected_score_utility(1,std::sqrt(136.),0,9) > 0);
}

TEST_CASE("dynamic score preserves points when saturated, but prioritizes a close win") {
    struct Estimate { float v, mu, sd; };
    auto compare = [](float center_mean, Estimate a, Estimate b, double weight=.2, int budget=600) {
        SearchPrediction root{.score_mean=center_mean};
        root.priors[0] = root.priors[1] = 1;
        SearchTree tree(std::array{0,1},root,{budget,1,weight});
        while (auto leaf = tree.next_leaf()) {
            auto [v,m,s] = leaf->front() ? b : a;
            auto child = single_prior(kPass,-v);
            child.score_mean = -m;
            child.score_stdev = s;
            tree.complete_leaf(leaf,child,std::array{kPass});
        }
        return std::pair(tree.root_edges(),tree.search_stats());
    };
    auto [lead,win] = compare(20,{.98f,20,3},{.98f,16,3});
    CHECK(lead[0].visits > lead[1].visits);
    CHECK(lead[0].mean_utility == Catch::Approx(1.067618).margin(.00001));
    CHECK(win.mean_value == Catch::Approx(.98));
    auto [behind,loss] = compare(-20,{-.98f,-20,3},{-.98f,-16,3});
    CHECK(behind[0].visits < behind[1].visits);
    CHECK(loss.mean_value == Catch::Approx(-.98));
    Estimate a{.12f,1,6}, b{.04f,5,8};
    auto close = compare(0,a,b).first;
    CHECK(close[0].visits > close[1].visits);
    auto higher = compare(0,a,b,.4).first;
    CHECK(higher[0].visits < higher[1].visits);
    auto varying = compare(0,{0,4,1},{0,4,12}).first;
    CHECK(varying[0].visits > varying[1].visits);
    auto pure = compare(0,{0,4,1},{0,4,12},0).first;
    CHECK(pure[0].visits == pure[1].visits);
    auto swapped = compare(0,{0,4,12},{0,4,1}).first;
    CHECK(swapped[0].visits < swapped[1].visits);
    auto mix = compare(0,{0,10,2},{0,-10,2},.2,2).second;
    CHECK(mix.score_mean == 0);
    CHECK(mix.score_stdev() == Catch::Approx(std::sqrt(104.)));
    CHECK(std::abs(mix.mean_utility) < 1e-10);
}

}  // namespace
}  // namespace xiaqi
