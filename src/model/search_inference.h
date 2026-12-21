#pragma once

#include "model/model.h"
#include <map>
#include <span>

namespace xiaqi {

/// int64 depths[B] -> 同设备 bool[B,1,1,T]。有效深度 0..T-1，true 表示该行可读的键。
torch::Tensor visible_prefix_keys(const torch::Tensor& depths, int64_t T);

struct InferenceRoot {
    uint64_t task, generation;
    int slot;
};

struct BranchInput {
    InferenceRoot root;
    std::span<const int> actions;        ///< 本段 ROOT 至新叶的动作，建立新段时为空。
    std::span<const int64_t> ancestors;  ///< 本段 ROOT 至父节点的整树编号，长度等于 actions。
    int64_t node;                       ///< 按成功扩展顺序编号，ROOT=0。
};

struct InferenceRoots {
    std::vector<InferenceRoot> handles;
    ModelOutput predictions;
};

struct ForwardCounts {
    int64_t batches = 0, samples = 0;
    std::map<int64_t,int64_t> batch_sizes;  ///< 实际行数 -> 物理前向次数，只记录出现过的批量。
    double milliseconds = 0;  ///< 仅 profile 模式测量；CUDA 上使用当前流事件。
};
struct InferenceStats {
    ForwardCounts encoder, preparation, root_decoder, prefix_decoder;
};

/// 一次采集任务独占模型的推理上下文。调用方保持模型、设备、权重稳定，所有方法串行。
/// 每次合批每槽至多一行。输出均为模型设备上的 FP32，序列维为 1，行序与请求一致。
/// 对象析构释放整池；只读整数句柄不延长张量寿命。
class SearchInference {
public:
    /// board_size 为正奇数，槽数、预算和单段动作上限 max_prefix_length 均为正，非法时抛
    /// std::invalid_argument。整树可跨越任意多个段。
    SearchInference(PolicyValueModel& model, int board_size, int slots, int max_budget, int max_prefix_length, bool cached,
                    bool profile = false);
    SearchInference(const SearchInference&) = delete;
    SearchInference& operator=(const SearchInference&) = delete;

    /// 对缓存未命中的观测合批编码。同步借用 FP32 [B,18,N,N]，返回设备 FP32 [B,N²+1,D]。
    /// 空批、形状或类型错误时抛 invalid_argument。
    torch::Tensor encode(const torch::Tensor& observations);
    /// 建立真实根，同槽换根使旧句柄失效。同步借用本任务 encode 得到的 memory，行与 slots 对应。
    /// 无效槽号、重复槽、形状或类型错误时抛 invalid_argument。
    InferenceRoots prepare_encoded(std::span<const int> slots, const torch::Tensor& memory);
    /// 每行携带有效真实根句柄、段内后缀及对应的整树祖先编号。
    /// 起段传空后缀。每批同为起段、真实根后缀或边界后缀。memory 的每行属于该段。
    /// 节点编号允许跳过棋规终局；过期句柄、跨段祖先或重复编号抛 invalid_argument。
    ModelOutput evaluate_segment(std::span<const BranchInput> leaves, const torch::Tensor& memory);
    const InferenceStats& stats() const { return stats_; }
    /// 实走或弃局时使该根失效，保留物理槽位供下一个根使用。
    void release(InferenceRoot root);
    int64_t prepared_roots() const { return prepared_; }
    int64_t cache_bytes() const;  ///< 两个 KV 池净字节数；完整前缀模式为零。
    int64_t real_memory_bytes() const { return bank_.memory_.defined() ? bank_.memory_.nbytes() : 0; }
private:
    void check(InferenceRoot root) const;
    ModelOutput decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves,
                             const PreparedRoot& root, const torch::Tensor& cross);
    PreparedRoot real_context(std::span<const int> slots, const torch::Tensor& ids, const torch::Tensor& memory);
    torch::Tensor real_cross(std::span<const int> slots, const torch::Tensor& ids) const;
    PolicyValueModel& model_;
    int side_, slots_, depth_;
    int64_t capacity_;
    uint64_t task_;
    std::vector<uint64_t> generations_;
    std::vector<int64_t> next_;
    int64_t prepared_ = 0;
    PreparedRoot bank_;
    torch::Tensor self_kv_, cross_kv_;
    RotaryAngles phases3_;
    bool profile_;
    InferenceStats stats_;
    std::vector<std::vector<int64_t>> segment_ids_;
};

}  // namespace xiaqi
