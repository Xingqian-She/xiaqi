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
    ++counts.batch_sizes[rows];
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

PositionTable checked_positions(PolicyValueModel& model, int side, int slots, int budget, int depth) {
    if (slots < 1 || !has_tengen(side) || budget < 1 || depth < 1)
        throw std::invalid_argument("invalid search inference dimensions");
    // 单次回传最多创建一个节点，任何可达路径都不可能长于整树预算。
    return PositionTable(model.config(),side,std::min(depth,budget),model.device());
}
}  // namespace

SearchInference::SearchInference(PolicyValueModel& model, int side, int slots, int budget, int depth,
                                 CacheMode mode, bool profile, int64_t forward_reserve)
    : model_(model), side_(side), slots_(slots), depth_(depth), capacity_(int64_t{budget}+1), task_(next_task++),
      positions_(checked_positions(model,side,slots,budget,depth)), profile_(profile) {
    c10::InferenceMode guard;
    model_.eval();
    const auto& c = model.config();
    const int64_t actions = int64_t{side}*side+1;
    budget_ = plan_cache(c,actions,slots,capacity_,mode,model.device(),forward_reserve);
    generations_.resize(slots);
    next_.resize(slots);
    prefixes_.assign(slots,std::vector<PrefixLink>(capacity_));
    const int d = c.width/c.heads;
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(model.device());
    try {
        if (budget_.root_kv)
            cross_kv_ = torch::empty({slots,c.dynamics_layers,2,c.heads,actions,d},options);
        if (budget_.self_kv) {
            self_kv_ = torch::empty({slots*capacity_,c.dynamics_layers,2,c.heads,c.latent_tokens,d},options);
            z_ = torch::empty({slots*capacity_,c.latent_tokens,c.width},options);
        }
    } catch (const c10::OutOfMemoryError&) {
        if (!model.device().is_cuda()) throw;
        cross_kv_.reset();
        self_kv_.reset();
        z_.reset();
        at::accelerator::emptyCache();
        budget_.fallback("fixed_pool_allocation_failed");
    }
    auto bytes = [](const torch::Tensor& t) { return t.defined() ? int64_t(t.nbytes()) : 0; };
    if (bytes(self_kv_) != budget_.self_kv || bytes(z_) != budget_.z || bytes(cross_kv_) != budget_.root_kv)
        throw std::logic_error("inference cache allocation differs from budget");
}

void SearchInference::check(InferenceRoot root) const {
    if (root.task != task_ || root.slot < 0 || root.slot >= slots_ || next_[root.slot] == 0 ||
        generations_[root.slot] != root.generation) throw std::invalid_argument("stale inference root");
}

void SearchInference::release(InferenceRoot root) {
    check(root);
    next_[root.slot] = 0;
}

CachedGroup SearchInference::snapshot(InferenceRoot root, int64_t node) const {
    check(root);
    if (!self_kv_.defined() || node < 0 || node >= next_[root.slot] || prefixes_[root.slot][node].parent < 0)
        throw std::invalid_argument("no cached group for node");
    const auto index = root.slot*capacity_+node;
    auto copy = [index](const torch::Tensor& pool) { return pool[index].to(torch::kCPU,torch::kFloat32,false,true); };
    return {copy(self_kv_),copy(z_)};
}

torch::Tensor SearchInference::encode(const torch::Tensor& obs) {
    c10::InferenceMode guard;
    if (!obs.defined() || obs.dim() != 4 || obs.size(0) < 1 || obs.scalar_type() != torch::kFloat32 ||
        obs.sizes() != at::IntArrayRef{obs.size(0),kObservationChannels,side_,side_})
        throw std::invalid_argument("expected board observations");
    return forward_call(stats_.encoder,obs.size(0),model_.device(),profile_,[&] {
        return model_.encode(obs.to(model_.device()));
    });
}

torch::Tensor SearchInference::project(const torch::Tensor& memory) {
    return forward_call(stats_.preparation,memory.size(0),model_.device(),profile_,[&] {
        return model_.dynamics_->root_kv(memory,positions_.board);
    });
}

InferenceRoots SearchInference::prepare_encoded(std::span<const int> slots, const torch::Tensor& memory) {
    c10::InferenceMode guard;
    if (slots.empty() || !memory.defined() || memory.device() != model_.device() ||
        memory.scalar_type() != torch::kFloat32 || memory.sizes() != at::IntArrayRef{int64_t(slots.size()),int64_t(side_)*side_+1,model_.config().width})
        throw std::invalid_argument("invalid root memory shape");
    std::vector<bool> seen(slots_);
    for (int s : slots) {
        if (s < 0 || s >= slots_ || seen[s]) throw std::invalid_argument("invalid or repeated root slot");
        seen[s] = true;
    }
    auto cross = project(memory);
    InferenceRoots result;
    for (int s : slots) {
        next_[s] = 0;
        std::ranges::fill(prefixes_[s],PrefixLink{});
        prefixes_[s][0].parent = 0;
        result.handles.push_back({task_,++generations_[s],s});
    }
    if (cross_kv_.defined())
        cross_kv_.index_copy_(0,indices(std::vector<int64_t>(slots.begin(),slots.end()),model_.device()),cross);
    result.predictions = decode_batch(slots,{},memory,cross);
    for (int s : slots) next_[s] = 1;
    prepared_ += slots.size();
    return result;
}

ModelOutput SearchInference::evaluate_segment(std::span<const BranchInput> leaves, const torch::Tensor& memory) {
    c10::InferenceMode guard;
    if (leaves.empty() || !memory.defined() || memory.sizes() != at::IntArrayRef{int64_t(leaves.size()),int64_t(side_)*side_+1,model_.config().width} ||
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
        for (size_t i = 0; i < row.ancestors.size(); ++i) {
            const auto id = row.ancestors[i];
            if (id < 0 || id >= next_[s]) throw std::invalid_argument("invalid prefix ancestor");
            const auto& link = prefixes_[s][id];
            if (link.parent != (i ? row.ancestors[i-1] : id) || (i && link.action != row.actions[i-1]))
                throw std::invalid_argument("ancestor chain or prefix action mismatch");
        }
        for (int a : row.actions) if (a < 0 || a > side_*side_) throw std::invalid_argument("invalid action");
        seen[s] = true;
        slots.push_back(s);
    }
    torch::Tensor cross;
    if (real && cross_kv_.defined()) {
        auto ids = indices(std::vector<int64_t>(slots.begin(),slots.end()),model_.device());
        cross = select_slots(cross_kv_,ids,slots);
        stats_.root_reuses += slots.size();
    } else {
        cross = project(memory);
    }
    auto out = decode_batch(slots,leaves,memory,cross);
    if (new_anchor) stats_.segment_roots += slots.size();
    for (const auto& row : leaves) {
        int s = row.root.slot;
        prefixes_[s][row.node] = new_anchor ? PrefixLink{static_cast<int>(row.node),-1}
                                            : PrefixLink{static_cast<int>(row.ancestors.back()),row.actions.back()};
        next_[s] = row.node+1;
    }
    return out;
}

ModelOutput SearchInference::decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves,
                                         const torch::Tensor& memory, const torch::Tensor& cross) {
    const int64_t B = slots.size();
    const bool root = leaves.empty() || leaves.front().actions.empty();
    const auto dev = model_.device();
    return forward_call(root ? stats_.root_decoder : stats_.prefix_decoder,B,dev,profile_,[&] {
        std::vector<int64_t> depths(B);
        for (size_t b = 0; b < leaves.size(); ++b) depths[b] = leaves[b].actions.size();
        const int64_t T = *std::ranges::max_element(depths)+1;
        std::vector<int64_t> coords(B*T);
        for (int64_t b=0; b<B; ++b) {
            for (int64_t i=0; i<depths[b]; ++i)
                coords[b*T+1+i] = action_memory_index(leaves[b].actions[i],memory.size(1)-1);
            ++stats_.leaf_depths[depths[b]];
            stats_.history_padding += T-1-depths[b];
            stats_.dynamics_groups += self_kv_.defined() ? 1 : depths[b]+1;
            if (!self_kv_.defined()) stats_.padded_groups += T-1-depths[b];
        }
        Prefix prefix{indices(coords,dev).view({B,T}),indices(depths,dev)};
        auto latent = positions_.latent_angles(prefix.slots);
        auto visible = leaf_mask(prefix,positions_.tokens);
        auto z = self_kv_.defined() ? append(slots,leaves,memory,cross,prefix,latent,visible)
            : forward_call(stats_.dynamics,B,dev,profile_,[&] {
                return model_.dynamics_->forward(memory,prefix,positions_,latent,cross);
            });
        return forward_call(stats_.prediction,B,dev,profile_,[&] {
            auto queries = positions_.leaf_queries(prefix.depths);
            return model_.readout(memory,z,positions_.board,queries,latent,visible);
        });
    });
}

torch::Tensor SearchInference::append(std::span<const int> slots, std::span<const BranchInput> leaves,
                                      const torch::Tensor& memory, const torch::Tensor& cross, const Prefix& prefix,
                                      const RotaryAngles& latent, const torch::Tensor& visible) {
    const int64_t B = slots.size(), T = prefix.groups();
    const auto dev = model_.device();
    const auto& c = model_.config();
    auto rows = torch::arange(B,prefix.depths.options());
    std::vector<int64_t> paths(B*T), targets(B);
    for (int64_t b=0; b<B; ++b) {
        const auto base = slots[b]*capacity_;
        targets[b] = base + (leaves.empty() ? 0 : leaves[b].node);
        if (T == 1) continue;
        // 当前列与填充只占临时位置，先用本段已初始化的 ROOT，不能读终局留下的空号。
        auto first = paths.begin()+b*T;
        std::fill_n(first,T,base+leaves[b].ancestors.front());
        std::ranges::transform(leaves[b].ancestors,first,[base](int64_t node) { return base+node; });
    }
    auto [window,history] = forward_call(stats_.gather,B,dev,profile_,[&] {
        std::vector<int64_t> kv_shape{B,T,c.dynamics_layers,2,c.heads,c.latent_tokens,c.width/c.heads};
        std::vector<int64_t> z_shape{B,T,c.latent_tokens,c.width};
        if (T == 1)
            return std::pair{torch::empty(kv_shape,self_kv_.options()),torch::empty(z_shape,z_.options())};
        auto path = indices(paths,dev);
        return std::pair{self_kv_.index_select(0,path).view(kv_shape),z_.index_select(0,path).view(z_shape)};
    });
    auto current = forward_call(stats_.dynamics,B,dev,profile_,[&] {
        return model_.dynamics_->append(memory,prefix,positions_,latent,cross,window,rows,visible);
    });
    return forward_call(stats_.write,B,dev,profile_,[&] {
        auto target = indices(targets,dev);
        self_kv_.index_copy_(0,target,window.index({rows,prefix.depths}));
        z_.index_copy_(0,target,current);
        history.index_put_({rows,prefix.depths},current);
        return history;
    });
}

}  // namespace xiaqi
