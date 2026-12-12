#include "model/search_inference.h"
#include "model/model_parts.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <c10/core/Event.h>
#include <ATen/DeviceAccelerator.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>

namespace xiaqi {
namespace {
std::atomic<uint64_t> next_task{1};

template<class F>
auto forward_call(ForwardCounts& counts, int64_t rows, torch::Device device, bool profile, F&& run) {
    ++counts.batches;
    counts.samples += rows;
    if (!profile) return run();
    if (device.is_cuda()) {
        auto stream = at::accelerator::getCurrentStream(device.index());
        c10::Event start(device.type(),c10::EventFlag::BACKEND_DEFAULT);
        c10::Event end(device.type(),c10::EventFlag::BACKEND_DEFAULT);
        start.record(stream);
        auto result = run();
        end.record(stream);
        end.synchronize();
        counts.milliseconds += start.elapsedTime(end);
        return result;
    }
    auto start = std::chrono::steady_clock::now();
    auto result = run();
    counts.milliseconds += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return result;
}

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

SearchInference::SearchInference(MuZeroModel& model, int side, int slots, int budget, int depth, bool cached,
                                 bool segmented, bool profile)
    : model_(model), side_(side), slots_(slots), depth_(depth), capacity_(int64_t{budget}+1), task_(next_task++),
      segmented_(segmented), profile_(profile) {
    if (slots < 1 || side < 1 || side%2 == 0 || budget < 1 || depth < 1)
        throw std::invalid_argument("invalid search inference dimensions");
    c10::InferenceMode guard;
    model_.eval();
    generations_.resize(slots);
    next_.resize(slots);
    auto& c = model.config();
    const int64_t tokens = int64_t{side}*side+1;
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(model.device());
    if (segmented) segment_ids_.assign(slots,std::vector<int64_t>(capacity_,-1));
    else bank_.memory_ = torch::empty({slots,tokens,c.width},options);
    bank_.policy_keys_ = torch::empty({slots,tokens,c.width},options);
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
    if (segmented_) throw std::logic_error("segmented roots require prepared memory");
    if (slots.empty() || !obs.defined() || obs.scalar_type() != torch::kFloat32 ||
        obs.sizes() != at::IntArrayRef{static_cast<int64_t>(slots.size()), kObservationChannels, side_, side_})
        throw std::invalid_argument("expected one board observation per root");
    return start(slots,encode(obs));
}

torch::Tensor SearchInference::encode(const torch::Tensor& obs) {
    c10::InferenceMode guard;
    return forward_call(stats_.encoder,obs.size(0),model_.device(),profile_,[&] {
        return model_.encode(obs.to(model_.device()));
    });
}

InferenceRoots SearchInference::prepare_encoded(std::span<const int> slots, const torch::Tensor& memory) {
    c10::InferenceMode guard;
    if (!segmented_) throw std::logic_error("external memory requires segmented mode");
    return start(slots,memory);
}

InferenceRoots SearchInference::start(std::span<const int> slots, const torch::Tensor& memory) {
    if (slots.empty() || memory.sizes() != at::IntArrayRef{int64_t(slots.size()),int64_t(side_)*side_+1,model_.config().width})
        throw std::invalid_argument("invalid root memory shape");
    std::vector<bool> seen(slots_);
    for (int s : slots) {
        if (s < 0 || s >= slots_ || seen[s]) throw std::invalid_argument("invalid or repeated root slot");
        seen[s] = true;
    }
    auto ids = indices(std::vector<int64_t>(slots.begin(), slots.end()), model_.device());
    auto root = forward_call(stats_.preparation,slots.size(),model_.device(),profile_,[&] {
        auto prepared = model_.prepare_root(memory);
        if (self_kv_.defined()) cross_kv_.index_copy_(0,ids,model_.decoder_->root_kv(memory,prepared.board_angles_));
        return prepared;
    });
    InferenceRoots result;
    for (int s : slots) {
        next_[s] = 0;
        if (segmented_) {
            std::ranges::fill(segment_ids_[s],-1);
            segment_ids_[s][0] = 0;
        }
        result.handles.push_back({task_,++generations_[s],s});
    }
    if (bank_.memory_.defined()) bank_.memory_.index_copy_(0,ids,root.memory_);
    bank_.policy_keys_.index_copy_(0,ids,root.policy_keys_);
    bank_.board_angles_ = root.board_angles_;
    result.predictions = decode_batch(slots,{},root,real_cross(slots,ids));
    for (int s : slots) next_[s] = 1;
    prepared_ += slots.size();
    return result;
}

ModelOutput SearchInference::evaluate(std::span<const BranchInput> leaves) {
    c10::InferenceMode guard;
    if (segmented_) throw std::logic_error("segmented branches require segment memory");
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
    auto ids = indices(std::vector<int64_t>(slots.begin(),slots.end()),model_.device());
    auto predictions = decode_batch(slots,leaves,real_context(slots,ids,select_slots(bank_.memory_,ids,slots)),real_cross(slots,ids));
    for (int s : slots) ++next_[s];
    return predictions;
}

PreparedRoot SearchInference::real_context(std::span<const int> slots, const torch::Tensor& ids, const torch::Tensor& memory) {
    auto root = bank_;
    root.memory_ = memory;
    root.policy_keys_ = select_slots(bank_.policy_keys_,ids,slots);
    return root;
}

torch::Tensor SearchInference::real_cross(std::span<const int> slots, const torch::Tensor& ids) const {
    return self_kv_.defined() ? select_slots(cross_kv_,ids,slots) : torch::Tensor{};
}

ModelOutput SearchInference::evaluate_segment(std::span<const BranchInput> leaves, const torch::Tensor& memory) {
    c10::InferenceMode guard;
    if (!segmented_ || leaves.empty() || memory.sizes() != at::IntArrayRef{int64_t(leaves.size()),int64_t(side_)*side_+1,model_.config().width} ||
        memory.device() != model_.device() || memory.scalar_type() != torch::kFloat32)
        throw std::invalid_argument("invalid segment batch");
    std::vector<bool> seen(slots_);
    std::vector<int> slots;
    const bool new_anchor = leaves.front().actions.empty();
    const bool real = !leaves.front().ancestors.empty() && leaves.front().ancestors.front() == 0;
    for (const auto& row : leaves) {
        check(row.root);
        int s = row.root.slot;
        if (seen[s] || row.node < next_[s] || row.node >= capacity_ || row.actions.size() > size_t(depth_) ||
            row.actions.size() != row.ancestors.size() || row.actions.empty() != new_anchor ||
            ((!row.ancestors.empty() && row.ancestors.front()==0) != real))
            throw std::invalid_argument("incompatible segment rows");
        for (auto id : row.ancestors)
            if (id < 0 || id >= next_[s] || segment_ids_[s][id] != row.ancestors.front())
                throw std::invalid_argument("ancestor belongs to a different segment");
        for (int a : row.actions) if (a < 0 || a > side_*side_) throw std::invalid_argument("invalid action");
        seen[s] = true;
        slots.push_back(s);
    }
    auto ids = indices(std::vector<int64_t>(slots.begin(),slots.end()),model_.device());
    torch::Tensor cross;
    auto root = real ? real_context(slots,ids,memory) :
        forward_call(stats_.preparation,slots.size(),model_.device(),profile_,[&] {
            auto prepared = model_.prepare_root(memory);
            if (self_kv_.defined()) cross = model_.decoder_->root_kv(memory,prepared.board_angles_);
            return prepared;
        });
    if (real) cross = real_cross(slots,ids);
    auto out = decode_batch(slots,leaves,root,cross);
    for (const auto& row : leaves) {
        int s = row.root.slot;
        segment_ids_[s][row.node] = new_anchor ? row.node : row.ancestors.front();
        next_[s] = row.node+1;
    }
    return out;
}

ModelOutput SearchInference::decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves,
                                         const PreparedRoot& root, const torch::Tensor& cross) {
    const int64_t B = slots.size();
    const bool root_token = leaves.empty() || leaves.front().actions.empty();
    auto dev = model_.device();
    return forward_call(root_token ? stats_.root_decoder : stats_.prefix_decoder,B,dev,profile_,[&]() -> ModelOutput {
        std::vector<int64_t> lengths(B);
        for (size_t b = 0; b < leaves.size(); ++b) lengths[b] = leaves[b].actions.size();
        const int64_t K = *std::ranges::max_element(lengths);
        auto depths = indices(lengths,dev);
        auto rows = torch::arange(B,depths.options());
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
            targets[b] = base + (leaves.empty() ? 0 : leaves[b].node);
            if (root_token) continue;
            const auto& leaf = leaves[b];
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
            cross,window,rows,depths,visible_prefix_keys(depths,T));
        self_kv_.index_copy_(0,indices(targets,dev),window.index({rows,depths}));
        return model_.readout(hidden,spatial,root.policy_keys_);
    });
}

}  // namespace xiaqi
