#include "model/search_inference.h"
#include "model/model_parts.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>
#include <c10/core/Event.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/cuda/CUDAGraph.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>

namespace xiaqi {
namespace {
std::atomic<uint64_t> next_task{1};

void count_batch(ForwardCounts& counts, int64_t rows) {
    ++counts.batches;
    counts.samples += rows;
    ++counts.batch_sizes[rows];
}

template<class F>
auto forward_call(ForwardCounts& counts, int64_t rows, torch::Device device, bool profile, F&& run) {
    count_batch(counts,rows);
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

bool contiguous_slots(std::span<const int> slots) {
    for (size_t i = 1; i < slots.size(); ++i)
        if (slots[i] != slots[i-1]+1) return false;
    return true;
}

PositionTable checked_positions(PolicyValueModel& model, int side, int slots, int budget, int depth) {
    if (slots < 1 || !has_tengen(side) || budget < 1 || depth < 1)
        throw std::invalid_argument("invalid search inference dimensions");
    // 单次回传最多创建一个节点，任何可达路径都不可能长于整树预算。
    return PositionTable(model.config(),side,std::min(depth,budget),model.device());
}
}  // namespace

// 分块连续存放。设备端的各字段共用同一块存储，普通批按需分配，录制时固定形状和地址。
struct SearchInference::DecodeIndices {
    torch::Tensor packed, slots, paths, targets;
    Prefix prefix;

    DecodeIndices(int64_t rows, int64_t groups, bool branch, bool need_ids, torch::Device device) {
        const int64_t cells = rows*groups;
        const auto slot_begin = cells+rows;
        const auto target_begin = slot_begin + (need_ids ? rows : 0);
        const auto path_begin = target_begin + (branch ? rows : 0);
        const bool gather = branch && groups > 1;
        packed = torch::empty({path_begin + (gather ? cells : 0)},torch::TensorOptions().dtype(torch::kInt64).device(device));
        prefix = {packed.narrow(0,0,cells).view({rows,groups}),packed.narrow(0,cells,rows)};
        if (need_ids) slots = packed.narrow(0,slot_begin,rows);
        if (branch) targets = packed.narrow(0,target_begin,rows);
        if (gather) paths = packed.narrow(0,path_begin,cells);
    }

    // 所有编号均已通过主机校验。额外填充行只读本批第一个真实根，不写缓存。
    void load(std::span<const int> ids, std::span<const BranchInput> leaves, int points,
              int64_t capacity, InferenceStats& stats) {
        const int64_t B = ids.size(), T = prefix.groups(), rows = prefix.depths.numel();
        auto host = packed.is_cpu() ? packed : torch::empty(packed.sizes(),torch::kInt64);
        host.zero_();
        auto data = host.mutable_data_ptr<int64_t>();
        auto field = [data](const torch::Tensor& t) { return t.defined() ? data+t.storage_offset() : nullptr; };
        auto lengths = field(prefix.depths), ids_out = field(slots), writes = field(targets), ancestors = field(paths);
        for (int64_t b=0; b<rows; ++b) {
            const int slot = b < B ? ids[b] : ids.front();
            const auto base = slot*capacity;
            if (ids_out) ids_out[b] = slot;
            if (b >= B) {
                if (ancestors) std::fill_n(ancestors+b*T,T,base);
                stats.padded_groups += writes ? 1 : T;
                continue;
            }
            const int64_t depth = leaves.empty() ? 0 : leaves[b].actions.size();
            for (int64_t i=0; i<depth; ++i)
                data[b*T+1+i] = action_memory_index(leaves[b].actions[i],points);
            lengths[b] = depth;
            if (writes) writes[b] = base + (leaves.empty() ? 0 : leaves[b].node);
            if (ancestors) {
                // 当前列和填充先读本段已初始化的 ROOT，不能读终局留下的空号。
                auto first = ancestors + b*T;
                const auto path = leaves[b].ancestors;
                std::fill_n(first,T,base+path.front());
                std::ranges::transform(path,first,[base](int64_t id) { return base+id; });
            }
            ++stats.leaf_depths[depth];
            stats.history_padding += T-1-depth;
            stats.dynamics_groups += writes ? 1 : depth+1;
            if (!writes) stats.padded_groups += T-1-depth;
        }
        if (!packed.is_cpu()) packed.copy_(host);
    }
};

struct SearchInference::DecodedRows {
    ModelOutput prediction;
    // 分支缓存的新增组，交给调用方只写回真实行。普通前缀没有这两项。
    torch::Tensor kv, z;
};

// 固定尺寸的纯前向。Encoder、段起点和新段后缀只接收与录制行数相同的小批。
// 真实根后缀可补齐到更大的批量。写回、选边和随机抽样都在图外。
struct SearchInference::BatchGraph {
    enum class Kind { Encoder, Root, RealPrefix, SegmentPrefix };
    Kind kind;
    torch::Tensor input, encoded, projection;
    std::optional<DecodeIndices> index;
    DecodedRows output;
    at::cuda::CUDAGraph graph;

    BatchGraph(SearchInference& task, Kind kind, int rows, int groups) : kind(kind) {
        const int side = task.side_;
        const auto options = task.cross_kv_.options();
        if (kind == Kind::Encoder) {
            input = torch::zeros({rows,kObservationChannels,side,side},options);
        } else {
            input = torch::zeros({rows,side*side+1,task.model_.config().width},options);
            index.emplace(rows,groups,task.self_kv_.defined(),true,task.model_.device());
            index->packed.zero_();
        }
        InferenceStats warmup;
        auto forward = [&] {
            if (kind == Kind::Encoder) {
                encoded = task.model_.encode(input);
                return;
            }
            auto cross = kind == Kind::RealPrefix ? task.cross_kv_.index_select(0,index->slots)
                                                  : task.model_.dynamics_->root_kv(input,task.positions_.board);
            if (kind == Kind::Root) projection = cross;
            output = task.run_network(input,*index,cross,warmup,false);
        };
        forward();
        forward();
        graph.capture_begin();
        try {
            forward();
        } catch (...) {
            graph.capture_end();
            throw;
        }
        graph.capture_end();
    }

    bool accepts(Kind request, int64_t rows) const {
        return kind == request && (rows == input.size(0) || (kind == Kind::RealPrefix && rows < input.size(0)));
    }

    void replay(const torch::Tensor& batch) {
        input.narrow(0,0,batch.size(0)).copy_(batch);
        graph.replay();
    }

    DecodedRows decode(const torch::Tensor& memory) {
        const int64_t n = memory.size(0);
        replay(memory);
        // 对外返回的预测不能被下一次重放覆盖。新增组由同一流立即写回，不交给调用者。
        const auto& pred = output.prediction;
        return {{pred.logits.narrow(0,0,n).clone(),pred.v.narrow(0,0,n).clone()},output.kv,output.z};
    }
};

SearchInference::~SearchInference() = default;

void SearchInference::prepare_graphs() {
    const auto dev = model_.device();
    if (!dev.is_cuda()) { stats_.graph_fallback = "not_cuda"; return; }
    if (!cross_kv_.defined()) { stats_.graph_fallback = "no_root_projection"; return; }
    if (depth_ == 1) { stats_.graph_fallback = "no_real_prefix"; return; }
    const auto start = std::chrono::steady_clock::now();
    // 首次录制和热身使用独立流。在编码缓存定额前完成，按实际剩余显存给 H₀ 分配空间。
    // 热身编号全为 0，只需初始化第一个槽位。真实根在首次使用前会重新写入。
    cross_kv_[0].zero_();
    if (self_kv_.defined()) {
        self_kv_[0].zero_();
        z_[0].zero_();
    }
    at::accelerator::getCurrentStream(dev.index()).synchronize();
    auto stream = c10::cuda::getStreamFromPool(false,dev.index());
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto groups = std::min<int64_t>({depth_,capacity_,5});
    constexpr std::array sizes{1,4,8,16,24,32,48,64};
    const int small = std::min(4,slots_);
    using Kind = BatchGraph::Kind;
    auto capture = [&](Kind kind, int rows, int length) {
        if (!cache_allowance(cache_memory(dev).free,budget_.forward_reserve)) return false;
        try {
            graphs_.push_back(std::make_unique<BatchGraph>(*this,kind,rows,length));
        } catch (const c10::OutOfMemoryError&) {
            return false;
        }
        stream.synchronize();
        return cache_allowance(cache_memory(dev).free,budget_.forward_reserve) > 0;
    };
    auto prepare = [&] {
        for (int n=1; n<=small; ++n) {
            if (!capture(Kind::Encoder,n,1) || !capture(Kind::Root,n,1) ||
                !capture(Kind::SegmentPrefix,n,groups)) return false;
        }
        for (int n : sizes) {
            if (!capture(Kind::RealPrefix,std::min(n,slots_),groups)) return false;
            if (n >= slots_) break;
        }
        return true;
    };
    if (prepare()) {
        stats_.graph_max_rows = std::min(slots_,sizes.back());
        stats_.graph_max_groups = groups;
        stats_.graph_exact_rows = small;
    } else {
        // 不保留不完整的录制组合，为常规前向和 H₀ 腾出空间。
        graphs_.clear();
        at::accelerator::emptyCache();
        stats_.graph_fallback = "insufficient_graph_memory";
    }
    stats_.graph_setup_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

SearchInference::SearchInference(PolicyValueModel& model, int side, int slots, int budget, int depth,
                                 CacheMode mode, InferenceOptions config)
    : model_(model), side_(side), slots_(slots), depth_(depth), capacity_(int64_t{budget}+1), task_(next_task++),
      positions_(checked_positions(model,side,slots,budget,depth)), profile_(config.profile) {
    c10::InferenceMode guard;
    model_.eval();
    const auto& c = model.config();
    const int64_t actions = int64_t{side}*side+1;
    budget_ = plan_cache(c,actions,slots,capacity_,mode,model.device(),config.forward_reserve_bytes);
    generations_.resize(slots);
    next_.resize(slots);
    prefixes_.assign(slots,std::vector<PrefixLink>(capacity_));
    const int d = c.width/c.heads;
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(model.device());
    try {
        if (budget_.root_kv)
            cross_kv_ = torch::empty({slots,c.dynamics_layers,2,c.heads,actions,d},options);
        if (budget_.self_kv) {
            rows_ = torch::arange(slots,options.dtype(torch::kInt64));
            self_kv_ = torch::empty({slots*capacity_,c.dynamics_layers,2,c.heads,c.latent_tokens,d},options);
            z_ = torch::empty({slots*capacity_,c.latent_tokens,c.width},options);
        }
    } catch (const c10::OutOfMemoryError&) {
        if (!model.device().is_cuda()) throw;
        cross_kv_.reset();
        rows_.reset();
        self_kv_.reset();
        z_.reset();
        at::accelerator::emptyCache();
        budget_.fallback("fixed_pool_allocation_failed");
    }
    auto bytes = [](const torch::Tensor& t) { return t.defined() ? int64_t(t.nbytes()) : 0; };
    if (bytes(self_kv_) != budget_.self_kv || bytes(z_) != budget_.z || bytes(cross_kv_) != budget_.root_kv)
        throw std::logic_error("inference cache allocation differs from budget");
    if (config.cuda_graphs) {
        if (mode == CacheMode::FullPrefix) throw std::invalid_argument("cuda_graphs requires a root projection");
        prepare_graphs();
    }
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
        for (const auto& g : graphs_) {
            if (g->accepts(BatchGraph::Kind::Encoder,obs.size(0))) {
                g->replay(obs);
                stats_.graph_encoded += obs.size(0);
                return g->encoded.clone();
            }
        }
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
    InferenceRoots result;
    for (int s : slots) {
        next_[s] = 0;
        std::ranges::fill(prefixes_[s],PrefixLink{});
        prefixes_[s][0].parent = 0;
        result.handles.push_back({task_,++generations_[s],s});
    }
    result.predictions = decode_batch(slots,{},memory);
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
    auto out = decode_batch(slots,leaves,memory);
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
                                         const torch::Tensor& memory) {
    const int64_t B = slots.size();
    const bool root = leaves.empty() || leaves.front().actions.empty();
    const bool reuse = !root && leaves.front().ancestors.front() == 0 && cross_kv_.defined();
    const bool store = leaves.empty() && cross_kv_.defined();
    const auto dev = model_.device();
    const bool branch = self_kv_.defined();
    int64_t groups = 1;
    for (const auto& row : leaves) groups = std::max(groups,int64_t(row.actions.size())+1);
    BatchGraph* graph = nullptr;
    if (groups <= stats_.graph_max_groups) {
        using Kind = BatchGraph::Kind;
        const auto kind = root ? Kind::Root : reuse ? Kind::RealPrefix : Kind::SegmentPrefix;
        for (const auto& g : graphs_) if (g->accepts(kind,B)) { graph = g.get(); break; }
    }

    // 录制时编号张量的地址不变。普通前向只按当前批的需要分配，连续槽不传编号。
    auto index = graph ? *graph->index
                       : DecodeIndices(B,groups,branch,(reuse || store) && !contiguous_slots(slots),dev);
    index.load(slots,leaves,memory.size(1)-1,capacity_,stats_);
    torch::Tensor cross;
    if (reuse) {
        stats_.root_reuses += B;
        if (index.slots.defined()) {
            if (!graph) cross = cross_kv_.index_select(0,index.slots);
            ++stats_.slot_gathers;
        } else {
            cross = cross_kv_.narrow(0,slots.front(),B);
            ++stats_.slot_views;
        }
    } else if (graph) count_batch(stats_.preparation,B);
    else cross = project(memory);
    return forward_call(root ? stats_.root_decoder : stats_.prefix_decoder,B,dev,profile_,[&] {
        if (graph) {
            if (reuse) {
                ++stats_.graph_batches;
                stats_.graph_rows += B;
                stats_.graph_padding += graph->input.size(0)-B;
            } else if (root) stats_.graph_roots += B;
            else stats_.graph_segment_prefixes += B;
            if (branch) count_batch(stats_.gather,B);
            count_batch(stats_.dynamics,B);
            count_batch(stats_.prediction,B);
        }
        auto decoded = graph ? graph->decode(memory) : run_network(memory,index,cross,stats_,profile_);
        if (store) {
            const auto kv = graph ? graph->projection : cross;
            if (index.slots.defined()) cross_kv_.index_copy_(0,index.slots,kv);
            else cross_kv_.narrow(0,slots.front(),B).copy_(kv);
        }
        if (!branch) return decoded.prediction;
        // 填充行没有树节点。只按通过校验的 B 个目标提交一次，不能写入其他盘或旧分支。
        return forward_call(stats_.write,B,dev,profile_,[&] {
            auto ids = index.targets.narrow(0,0,B);
            self_kv_.index_copy_(0,ids,decoded.kv.narrow(0,0,B));
            z_.index_copy_(0,ids,decoded.z.narrow(0,0,B));
            return decoded.prediction;
        });
    });
}

SearchInference::DecodedRows SearchInference::run_network(const torch::Tensor& memory, const DecodeIndices& index,
                                                          const torch::Tensor& cross, InferenceStats& stats, bool profile) {
    const auto& prefix = index.prefix;
    const int64_t B = memory.size(0), T = prefix.groups();
    const auto dev = model_.device();
    auto latent = positions_.latent_angles(prefix.slots);
    auto visible = leaf_mask(prefix,positions_.tokens);
    DecodedRows result;
    torch::Tensor z;
    if (self_kv_.defined()) {
        const auto& c = model_.config();
        auto rows = rows_.narrow(0,0,B);
        auto [window,history] = forward_call(stats.gather,B,dev,profile,[&] {
            std::vector<int64_t> kv_shape{B,T,c.dynamics_layers,2,c.heads,c.latent_tokens,c.width/c.heads};
            std::vector<int64_t> z_shape{B,T,c.latent_tokens,c.width};
            if (T == 1)
                return std::pair{torch::empty(kv_shape,self_kv_.options()),torch::empty(z_shape,z_.options())};
            return std::pair{self_kv_.index_select(0,index.paths).view(kv_shape),z_.index_select(0,index.paths).view(z_shape)};
        });
        result.z = forward_call(stats.dynamics,B,dev,profile,[&] {
            return model_.dynamics_->append(memory,prefix,positions_,latent,cross,window,rows,visible);
        });
        result.kv = window.index({rows,prefix.depths});
        history.index_put_({rows,prefix.depths},result.z);
        z = history;
    } else {
        z = forward_call(stats.dynamics,B,dev,profile,[&] {
            return model_.dynamics_->forward(memory,prefix,positions_,latent,cross);
        });
    }
    result.prediction = forward_call(stats.prediction,B,dev,profile,[&] {
        auto queries = positions_.leaf_queries(prefix.depths);
        return model_.readout(memory,z,positions_.board,queries,latent,visible);
    });
    return result;
}

}  // namespace xiaqi
