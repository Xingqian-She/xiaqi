#include "training/adamw_state.h"
#include <cmath>
#include <unordered_map>

namespace xiaqi {
namespace {

torch::Tensor copy_to(const torch::Tensor& value, torch::Device device) {
    if (!value.defined()) return {};
    return value.detach().to(device, value.scalar_type(), false, true);
}

}  // namespace

AdamWSnapshot initial_adamw(const PolicyValueModel& model, AdamWSettings options) {
    options.validate();
    AdamWSnapshot result{{{options, {}}, {options, {}}}, {}};
    result.groups[1].options.weight_decay = 0;
    // Linear 和 Conv2d 注册 weight。CLS、ROOT、组内身份向量、归一化和 LayerScale 属于零衰减组。
    for (const auto& p : model.named_parameters()) {
        auto& group = result.groups[p.key().ends_with(".weight") ? 0 : 1];
        group.names.push_back(p.key());
    }
    return result;
}

std::unique_ptr<torch::optim::AdamW> restore_adamw(PolicyValueModel& model, const AdamWSnapshot& snapshot, int64_t step) {
    validate_snapshot(snapshot, model, step);
    auto parameters = model.named_parameters();
    std::vector<torch::optim::OptimizerParamGroup> groups;
    for (const auto& g : snapshot.groups) {
        std::vector<torch::Tensor> members;
        for (const auto& name : g.names) members.push_back(parameters[name]);
        auto options = std::make_unique<torch::optim::AdamWOptions>(g.actual_lr);
        options->betas({g.options.beta1, g.options.beta2}).weight_decay(g.options.weight_decay)
               .eps(g.options.eps).amsgrad(g.options.amsgrad);
        groups.emplace_back(std::move(members), std::move(options));
    }
    auto optimizer = std::make_unique<torch::optim::AdamW>(groups);
    for (const auto& [name, m] : snapshot.moments) {
        auto& p = parameters[name];
        auto state = std::make_unique<torch::optim::AdamWParamState>();
        state->step(m.step);
        state->exp_avg(copy_to(m.first, p.device()));
        state->exp_avg_sq(copy_to(m.second, p.device()));
        state->max_exp_avg_sq(copy_to(m.max_second, p.device()));
        optimizer->state()[p.unsafeGetTensorImpl()] = std::move(state);
    }
    return optimizer;
}

AdamWSnapshot snapshot_adamw(const PolicyValueModel& model, const torch::optim::AdamW& optimizer,
                             std::span<const AdamWSettings> schedules) {
    if (!schedules.empty() && schedules.size() != optimizer.param_groups().size())
        throw std::invalid_argument("expected one learning rate schedule per optimizer group");
    std::unordered_map<void*, std::string> names;
    for (const auto& p : model.named_parameters()) names.emplace(p.value().unsafeGetTensorImpl(), p.key());
    AdamWSnapshot result;
    for (const auto& g : optimizer.param_groups()) {
        const auto& o = static_cast<const torch::optim::AdamWOptions&>(g.options());
        auto [beta1, beta2] = o.betas();
        AdamWGroup group{{o.lr(), beta1, beta2, o.eps(), o.weight_decay(), o.amsgrad()}, {}};
        if (!schedules.empty()) {
            const auto& schedule = schedules[result.groups.size()];
            group.options.lr = schedule.lr;
            group.options.warmup_steps = schedule.warmup_steps;
        }
        for (const auto& p : g.params()) {
            auto key = p.unsafeGetTensorImpl();
            const auto& name = names.at(key);
            group.names.push_back(name);
            auto it = optimizer.state().find(key);
            if (it == optimizer.state().end()) continue;
            const auto& state = static_cast<const torch::optim::AdamWParamState&>(*it->second);
            result.moments.emplace(name, AdamWMoments{state.step(), copy_to(state.exp_avg(), torch::kCPU),
                copy_to(state.exp_avg_sq(), torch::kCPU), copy_to(state.max_exp_avg_sq(), torch::kCPU)});
        }
        result.groups.push_back(std::move(group));
    }
    return result;
}

void validate_update(const torch::optim::AdamW& optimizer) {
    torch::NoGradGuard guard;
    std::vector<torch::Tensor> checks;
    for (const auto& group : optimizer.param_groups()) {
        for (const auto& p : group.params()) {
            checks.push_back(p.isfinite().all());
            auto it = optimizer.state().find(p.unsafeGetTensorImpl());
            if (it == optimizer.state().end()) continue;
            auto& state = static_cast<const torch::optim::AdamWParamState&>(*it->second);
            checks.push_back(state.exp_avg().isfinite().all());
            checks.push_back(state.exp_avg_sq().isfinite().all());
            if (state.max_exp_avg_sq().defined()) checks.push_back(state.max_exp_avg_sq().isfinite().all());
        }
    }
    if (!torch::stack(checks).all().item<bool>()) throw std::runtime_error("non-finite AdamW update");
}

double clip_global_norm(std::span<const torch::Tensor> parameters, double maximum) {
    if (!std::isfinite(maximum) || maximum <= 0) throw std::invalid_argument("invalid gradient norm limit");
    torch::NoGradGuard guard;
    std::vector<torch::Tensor> norms;
    for (const auto& p : parameters) if (p.grad().defined()) norms.push_back(p.grad().norm());
    double norm = norms.empty() ? 0 : torch::stack(norms).norm().item<double>();
    if (!std::isfinite(norm)) throw std::runtime_error("non-finite global gradient norm");
    if (norm > maximum) {
        for (const auto& p : parameters) if (p.grad().defined()) p.grad().mul_(maximum / norm);
    }
    return norm;
}

}  // namespace xiaqi
