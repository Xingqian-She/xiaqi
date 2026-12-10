#pragma once

#include "model/model.h"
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
    std::span<const int> actions;        ///< 真实根至新叶的非空动作前缀。
    std::span<const int64_t> ancestors;  ///< 同一树依次经过的 ROOT 至父节点编号。
    int64_t node;                       ///< 按成功扩展顺序编号，ROOT=0。
};

struct InferenceRoots {
    std::vector<InferenceRoot> handles;
    ModelOutput predictions;
};

/// 一次采集任务独占模型的推理上下文。调用方保持模型、设备、权重稳定，所有方法串行。
/// 每次合批每槽至多一行。输出均为模型设备上的 FP32，序列维为 1，行序与请求一致。
/// 对象析构释放整池；只读整数句柄不延长张量寿命。
class SearchInference {
public:
    SearchInference(MuZeroModel& model, int board_size, int slots, int max_budget, int max_depth, bool cached);
    SearchInference(const SearchInference&) = delete;
    SearchInference& operator=(const SearchInference&) = delete;

    /// 同槽换根使旧句柄失效。obs 为 FP32 [B,18,N,N]，第 b 行对应 slots[b]。
    /// 每行只编码、准备一次。无效槽号、重复或形状错误抛 invalid_argument。
    InferenceRoots prepare(std::span<const int> slots, const torch::Tensor& obs);
    /// 同步借用当前 MCTS 请求的路径及 pending_nodes 编号，返回末位隐状态和三头结果。
    /// 调用者负责将同一请求的动作与祖先配对。错任务、过期、越界或新节点编号不连续抛异常。
    ModelOutput evaluate(std::span<const BranchInput> leaves);
    /// 实走或弃局时使该根失效，保留物理槽位供下一个根使用。
    void release(InferenceRoot root);
    int64_t prepared_roots() const { return prepared_; }
    int64_t cache_bytes() const;  ///< 两个 KV 池净字节数；完整前缀模式为零。
private:
    void check(InferenceRoot root) const;
    ModelOutput decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves);
    MuZeroModel& model_;
    int side_, slots_, depth_;
    int64_t capacity_;
    uint64_t task_;
    std::vector<uint64_t> generations_;
    std::vector<int64_t> next_;
    int64_t prepared_ = 0;
    PreparedRoot bank_;
    torch::Tensor self_kv_, cross_kv_;
    RotaryAngles phases3_;
};

}  // namespace xiaqi
