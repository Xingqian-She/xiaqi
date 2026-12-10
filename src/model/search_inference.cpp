#include "model/search_inference.h"
#include "model/model_parts.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <atomic>
#include <numeric>

namespace xiaqi {
namespace {
std::atomic<uint64_t> next_task{1};

torch::Tensor indices(const std::vector<int64_t>& values, torch::Device device) {
    return torch::tensor(values,torch::kInt64).to(device);
}

// 连续盘槽可直接作为一个视图交给 SDPA，离散盘槽才复制相应的根。
torch::Tensor select_slots(const torch::Tensor& bank, const torch::Tensor& ids, std::span<const int> slots) {
    for (size_t i = 1; i < slots.size(); ++i)
        if (slots[i] != slots[i-1]+1) return bank.index_select(0,ids);
    return bank.narrow(0,slots.front(),slots.size());
}
}  // namespace

torch::Tensor visible_prefix_keys(const torch::Tensor& depths, int64_t T) {
    return (torch::arange(T,depths.options()).unsqueeze(0) <= depths.unsqueeze(1)).unsqueeze(1).unsqueeze(1);
}

SearchInference::SearchInference(MuZeroModel& model, int side, int slots, int budget, int depth, bool cached)
    : model_(model), side_(side), slots_(slots), depth_(depth), capacity_(int64_t{budget}+1), task_(next_task++) {
    if (slots < 1 || side < 1 || side%2 == 0 || budget < 1 || depth < 1)
        throw std::invalid_argument("invalid search inference dimensions");
    c10::InferenceMode guard;
    model_.eval();
    generations_.resize(slots);
    next_.resize(slots);
    auto& c = model.config();
    const int64_t tokens = int64_t{side}*side+1;
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(model.device());
    bank_.memory_ = torch::empty({slots,tokens,c.width},options);
    bank_.policy_keys_ = torch::empty_like(bank_.memory_);
    bank_.board_size_ = side;
    bank_.owner_ = model.policy_;
    if (cached) {
        int d = c.width/c.heads;
        self_kv_ = torch::empty({slots*capacity_,c.decoder_layers,2,c.heads,d},options);
        cross_kv_ = torch::empty({slots,c.decoder_layers,2,c.heads,tokens,d},options);
        auto positions = torch::arange(tokens,options.dtype(torch::kInt64)).unsqueeze(1).expand({tokens,int64_t{depth}+1});
        auto angles = prefix_angles_3d(side,positions,d,c.board_rope_base,c.depth_rope_base);
        phases3_ = {angles.cosine.squeeze(1),angles.sine.squeeze(1)};
    }
}

int64_t SearchInference::cache_bytes() const {
    return self_kv_.defined() ? self_kv_.nbytes()+cross_kv_.nbytes() : 0;
}

void SearchInference::check(InferenceRoot root) const {
    if (root.task != task_ || root.slot < 0 || root.slot >= slots_ || next_[root.slot] == 0 ||
        generations_[root.slot] != root.generation) throw std::invalid_argument("stale inference root");
}

void SearchInference::release(InferenceRoot root) {
    check(root);
    next_[root.slot] = 0;
}

InferenceRoots SearchInference::prepare(std::span<const int> slots, const torch::Tensor& obs) {
    c10::InferenceMode guard;
    if (slots.empty() || !obs.defined() || obs.scalar_type() != torch::kFloat32 ||
        obs.sizes() != at::IntArrayRef{static_cast<int64_t>(slots.size()), kObservationChannels, side_, side_})
        throw std::invalid_argument("expected one board observation per root");
    std::vector<bool> seen(slots_);
    for (int s : slots) {
        if (s < 0 || s >= slots_ || seen[s]) throw std::invalid_argument("invalid or repeated root slot");
        seen[s] = true;
    }
    auto root = model_.prepare_root(model_.encode(obs.to(model_.device())));
    auto ids = indices(std::vector<int64_t>(slots.begin(), slots.end()), model_.device());
    InferenceRoots result;
    for (int s : slots) {
        next_[s] = 0;
        result.handles.push_back({task_,++generations_[s],s});
    }
    bank_.memory_.index_copy_(0,ids,root.memory_);
    bank_.policy_keys_.index_copy_(0,ids,root.policy_keys_);
    bank_.board_angles_ = root.board_angles_;
    if (self_kv_.defined()) cross_kv_.index_copy_(0,ids,model_.decoder_->root_kv(root.memory_,root.board_angles_));
    result.predictions = decode_batch(slots,{});
    for (int s : slots) next_[s] = 1;
    prepared_ += slots.size();
    return result;
}

ModelOutput SearchInference::evaluate(std::span<const BranchInput> leaves) {
    c10::InferenceMode guard;
    if (leaves.empty()) throw std::invalid_argument("empty leaf batch");
    std::vector<int> slots;
    std::vector<bool> seen(slots_);
    for (const auto& leaf : leaves) {
        check(leaf.root);
        int s = leaf.root.slot;
        if (seen[s] || leaf.actions.empty() || leaf.actions.size() > static_cast<size_t>(depth_) ||
            leaf.ancestors.size() != leaf.actions.size() || leaf.ancestors.front() != 0 ||
            leaf.node != next_[s] || leaf.node >= capacity_)
            throw std::invalid_argument("invalid search branch or repeated slot");
        for (auto n : leaf.ancestors) if (n < 0 || n >= next_[s]) throw std::invalid_argument("invalid ancestor");
        for (int a : leaf.actions) if (a < 0 || a > int64_t{side_}*side_) throw std::invalid_argument("invalid action");
        seen[s] = true;
        slots.push_back(s);
    }
    auto predictions = decode_batch(slots,leaves);
    for (int s : slots) ++next_[s];
    return predictions;
}

ModelOutput SearchInference::decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves) {
    const int64_t B = slots.size();
    const bool root_token = leaves.empty();
    auto dev = model_.device();
    auto ids = indices(std::vector<int64_t>(slots.begin(), slots.end()), dev);
    PreparedRoot root = bank_;
    root.memory_ = select_slots(bank_.memory_,ids,slots);
    root.policy_keys_ = select_slots(bank_.policy_keys_,ids,slots);
    std::vector<int64_t> lengths(B);
    for (size_t b = 0; b < leaves.size(); ++b) lengths[b] = leaves[b].actions.size();
    const int64_t K = *std::ranges::max_element(lengths);
    auto depths = indices(lengths,dev);
    auto rows = torch::arange(B,ids.options());
    if (!self_kv_.defined()) {
        std::vector<int64_t> actions(B*K);
        for (size_t b = 0; b < leaves.size(); ++b)
            std::ranges::copy(leaves[b].actions,actions.begin()+b*K);
        auto out = model_.decode(root,indices(actions,dev).view({B,K}),depths);
        if (!K) return out;
        auto last = [&](const torch::Tensor& t) { return t.index({rows,depths}).unsqueeze(1); };
        return {last(out.hidden),last(out.logits),last(out.v),last(out.d)};
    }

    // 填充列及尚待写入的当前列均指向本盘已初始化的 ROOT。根初始化本身不读祖先。
    const auto T = K+1;
    std::vector<int64_t> paths(B*T), targets(B), actions(B);
    for (int64_t b = 0; b < B; ++b) {
        auto base = slots[b]*capacity_;
        targets[b] = base;
        if (root_token) continue;
        const auto& leaf = leaves[b];
        targets[b] += leaf.node;
        actions[b] = leaf.actions.back();
        auto first = paths.begin()+b*T;
        std::fill_n(first,T,base);
        std::ranges::transform(leaf.ancestors,first,[base](int64_t parent) { return base+parent; });
    }
    const auto& c = model_.config();
    std::vector<int64_t> shape{B,T,c.decoder_layers,2,c.heads,c.width/c.heads};
    auto window = root_token ? torch::empty(shape,self_kv_.options()) :
                               self_kv_.index_select(0,indices(paths,dev)).view(shape);
    auto coords = root_token ? torch::zeros_like(rows) : action_memory_indices(indices(actions,dev),int64_t{side_}*side_);
    auto spatial = select_angles(root.board_angles_,coords.unsqueeze(1));
    auto phase = [&](const torch::Tensor& angles) { return angles.index({coords,depths}).view({B,1,1,-1}); };
    RotaryAngles self_angles{phase(phases3_.cosine),phase(phases3_.sine)};
    auto hidden = model_.decoder_->incremental(root.memory_,coords,root_token,self_angles,spatial,
        select_slots(cross_kv_,ids,slots),window,rows,depths,visible_prefix_keys(depths,T));
    self_kv_.index_copy_(0,indices(targets,dev),window.index({rows,depths}));
    return model_.readout(hidden,spatial,root.policy_keys_);
}

}  // namespace xiaqi
