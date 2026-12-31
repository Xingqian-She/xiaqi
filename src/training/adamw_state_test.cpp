#include "training/training_test_data.h"
#include <set>

namespace xiaqi {
namespace {
using namespace training_test;

TEST_CASE("each registered parameter has the specified decoupled shrinkage with a defined zero gradient") {
    PolicyValueModel model(test_model::small());
    AdamWSettings options{.lr = .1, .weight_decay = .2, .amsgrad = true};
    auto config = initial_adamw(model,options);
    auto opt = restore_adamw(model,config,0);
    auto params = model.named_parameters();
    std::set<std::string> members;
    for (auto& g : config.groups) {
        for (auto& name : g.names) {
            REQUIRE(members.insert(name).second);
            // S 按组装成矩阵，仍和 ROOT、CLS 一样零衰减。
            bool matrix = params[name].dim() >= 2 && name != "dynamics.input.identities";
            CHECK(g.options.weight_decay == (matrix ? .2 : 0.));
        }
    }
    CHECK(members.size() == params.size());
    {
        torch::NoGradGuard guard;
        for (auto& p : params) {
            p.value().fill_(2);
            p.value().mutable_grad() = torch::zeros_like(p.value());
        }
    }
    opt->step();
    for (auto& p : params) {
        CAPTURE(p.key());
        auto expected = p.value().dim() >= 2 && p.key() != "dynamics.input.identities" ? 2*(1-.1*.2) : 2.;
        CHECK(torch::allclose(p.value(),torch::full_like(p.value(),expected)));
    }
    auto snapshot = snapshot_adamw(model,*opt);
    for (auto& [name,m] : snapshot.moments) {
        CHECK(m.step == 1);
        CHECK(m.first.count_nonzero().item<int>() == 0);
        CHECK(m.second.count_nonzero().item<int>() == 0);
        CHECK(m.max_second.defined());
    }
    // 调换同组登记顺序，恢复仍按参数名找到各自的矩。
    std::reverse(snapshot.groups[0].names.begin(),snapshot.groups[0].names.end());
    int i = 0;
    for (auto& [name,m] : snapshot.moments) m.first.fill_(++i);
    auto restored = restore_adamw(model,snapshot,1);
    same_history(snapshot,snapshot_adamw(model,*restored));
}

TEST_CASE("every zero-decay group identity learns and resumes with its own moments") {
    PolicyValueModel model(test_model::small());
    auto optimizer = restore_adamw(model,initial_adamw(model,{.lr=.1,.weight_decay=.2}),0);
    const std::string name = "dynamics.input.identities";
    auto s = model.named_parameters()[name];
    auto before = s.detach().clone();
    s.mutable_grad() = torch::ones_like(s);
    s.mutable_grad()[1].mul_(-1);
    optimizer->step();
    CHECK(torch::allclose(s,before-.1*s.grad(),1e-5,1e-6));
    const auto snapshot = snapshot_adamw(model,*optimizer);
    REQUIRE(snapshot.moments.size() == 1);
    CHECK(snapshot.moments.at(name).step == 1);
    CHECK(snapshot.moments.at(name).first[0].min().item<float>() > 0);
    CHECK(snapshot.moments.at(name).first[1].max().item<float>() < 0);
    auto resumed = restore_adamw(model,snapshot,1);
    same_history(snapshot,snapshot_adamw(model,*resumed));
}

TEST_CASE("global norm clips a pair of gradients once and preserves a sub-limit pair exactly") {
    auto options = torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true);
    std::vector params{torch::ones({1},options),torch::ones({1},options),torch::ones({1},options)};
    for (double scale : {1.,.1}) {
        params[0].mutable_grad() = torch::full({1}, 3*scale);
        params[1].mutable_grad() = torch::full({1}, 4*scale);
        auto before = params[0].grad().clone();
        CHECK(close(clip_global_norm(params),5*scale));
        auto after = torch::cat({params[0].grad(), params[1].grad()}).norm().item<double>();
        CHECK(close(after, std::min(5*scale,1.)));
        if (scale < 1) CHECK(torch::equal(params[0].grad(),before));
        CHECK_FALSE(params[2].grad().defined());
        torch::optim::AdamW optimizer(params);
        optimizer.step();
        const auto& slot = static_cast<const torch::optim::AdamWParamState&>(
            *optimizer.state().at(params[0].unsafeGetTensorImpl()));
        CHECK(close(slot.exp_avg().item<double>(), .1 * std::min(3*scale,.6)));
        CHECK(optimizer.state().count(params[2].unsafeGetTensorImpl()) == 0);
    }
}

}  // namespace
}  // namespace xiaqi
