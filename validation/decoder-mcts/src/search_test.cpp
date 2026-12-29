#include "search.h"
#include "go_observation/root_observation.h"
#include <catch2/catch_test_macros.hpp>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cmath>

using namespace validation;

TEST_CASE("A takes the first legal maximum without expanding a child") {
    GoEnv env = replay({kBoard9}, {0});
    SearchPrediction p(kBoard9);
    p.priors[0] = 99;
    p.priors[7] = p.priors[81] = 1;
    auto row = direct(env, p);
    CHECK(row.at("action")==7);
    CHECK_FALSE(row.contains("search"));
    p.priors[81] = 2;
    CHECK(direct(env,p).at("action")==81);
    p.priors[7] = p.priors[81] = 0;
    row = direct(env,p);
    CHECK(row.at("fallback")==true);
    CHECK(row.at("action")==1);
    CHECK(row.at("prior")[0]==1./81);
    CHECK(env.move_count()==1);
}

TEST_CASE("whole game history is used for ko, pass and final scoring") {
    auto env = replay({kBoard9}, {9,0,81,2,81,10,1});
    CHECK_FALSE(env.is_legal(0));
    CHECK_THROWS(replay({kBoard9}, {9,0,81,2,81,10,1,0}));
    CHECK(ending(replay({kBoard9}, {81,81})).at("black_margin")==-7);
    CHECK(ending(replay({kBoard9,7,1},{40})).at("black_margin")==74);
    CHECK(ending(replay({kBoard9,7,2},{81,81})).at("end_reason")=="two_passes");
    CHECK_THROWS(replay({kBoard9}, {81,81,1}));
}

TEST_CASE("batched decisions match standard per-move visit counts and next-player backup") {
    torch::manual_seed(454);
    PolicyValueModel model({32,4,64,2,2});
    std::vector<GoEnv> roots{replay({kBoard9}, {40,41}),replay({kBoard9}, {0,81})};
    for (Method m : {Method{20,5,6},Method{13,0,2},Method{14,5,1},Method{15,5,5},Method{7,1,6}}) {
        auto batch = decide(model,roots,m);
        for (int i : {0,1}) {
            auto env = roots[i];
            auto reference = search_and_play(env,model_root_evaluator(model),{m.budget,m.depth},m.segment);
            REQUIRE(reference.has_value());
            CHECK(reference->move.action == batch[i].at("action"));
            auto& votes = batch[i]["search"]["visits"];
            REQUIRE(votes.size()==reference->move.visits.size());
            for (size_t j=0; j<votes.size(); ++j) {
                CHECK(votes[j][0]==reference->move.visits[j].action);
                CHECK(votes[j][1]==reference->move.visits[j].count);
                if (votes[j][1]==1) CHECK(votes[j][2].get<double>() == -votes[j][3].get<double>());
            }
        }
    }
    auto repeated = decide(model,{GoEnv({kBoard9})},{100,1,6})[0]["search"];
    CHECK(repeated.at("backups").at("1")==100);
    CHECK(repeated.at("predicted").at("1")<=82);
}

TEST_CASE("fifth nonterminal leaf re-encodes only for E, terminal always takes precedence") {
    // 加大策略增益，让小预算的测试树沿尖锐先验深入。只选在五手内未双停的测试输入。
    bool reached = false;
    for (int seed=1; seed<=20 && !reached; ++seed) {
        torch::manual_seed(seed);
        PolicyValueModel model({32,4,64,2,2});
        {
            torch::NoGradGuard no_grad;
            model.named_parameters()["policy.gain_raw"].fill_(1000);
        }
        auto b = decide(model,{GoEnv({kBoard9})},{12,5,6})[0]["search"];
        if (!b.at("predicted").contains("5")) continue;
        reached = true;
        CHECK(b.at("reencoded")==0);
        CHECK(b.at("suffixes").contains("5"));
        auto e = decide(model,{GoEnv({kBoard9})},{12,5,5})[0]["search"];
        CHECK(e.at("reencoded")==e.at("predicted").at("5"));
        auto cap = decide(model,{GoEnv({kBoard9,7,5})},{12,5,5})[0]["search"];
        CHECK(cap.at("terminals").contains("5"));
        CHECK(cap.at("reencoded")==0);
    }
    CHECK(reached);
}

TEST_CASE("each shared target agrees with a single truncated prefix, including odd depths") {
    torch::manual_seed(111);
    PolicyValueModel model({32,4,64,2,2});
    engine::Settings settings;
    settings.selfplay_by_size.emplace(9,SelfPlayOptions{});
    std::vector<int> actions{40,41,31,33,50,51,81,81};
    auto final = replay({kBoard9},actions).result().value();
    Json game{{"actions",actions},{"black_result",final.black_result}};
    auto rows=diagnose(settings,Json{{"old",false},{"game",game}},{&model});
    REQUIRE(rows.size()==3);
    auto evaluate=model_root_evaluator(model);
    for (int j=5;j<8;++j) {
        const auto& row=rows[j-5];
        REQUIRE(row.at("ply")==j);
        CHECK(row.at("z")==final.black_result*(j%2 ? -1 : 1));
        for (int d=0;d<=5;++d) {
            GoEnv env({kBoard9});
            for (int t=0;t<j-d;++t) REQUIRE(env.play(actions[t]));
            auto root=evaluate(root_observation(env));
            auto prediction=d==0 ? root.prediction :
                root.evaluate_leaf(std::span<const int>(actions).subspan(j-d,d));
            const auto& actual=row.at("predictions")[d];
            CHECK(std::abs(actual.at("v").get<double>()-prediction.value)<1e-5);
            for (int a=0;a<=81;++a)
                REQUIRE(std::abs(std::exp(actual.at("log_p")[a].get<double>())-prediction.priors[a])<1e-5);
        }
    }
}
