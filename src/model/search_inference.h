#pragma once

#include "model/cache_budget.h"
#include "model/prefix.h"
#include <map>
#include <span>

namespace xiaqi {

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

struct CachedGroup {
    torch::Tensor self_kv;  ///< [动力学层,2,头,M,d]，K 已旋转。
    torch::Tensor z;        ///< [M,D]，最终动力学状态。
};

struct ForwardCounts {
    int64_t batches = 0, samples = 0;
    std::map<int64_t,int64_t> batch_sizes;  ///< 有效行数 -> 前向次数，不计图重放的额外填充行。
    double milliseconds = 0;  ///< 仅 profile 模式测量；CUDA 上使用当前流事件。
};
struct InferenceStats {
    ForwardCounts encoder, preparation, root_decoder, prefix_decoder;
    ForwardCounts dynamics, prediction, gather, write;
    int64_t dynamics_groups = 0, padded_groups = 0, history_padding = 0;
    int64_t root_reuses = 0, segment_roots = 0;
    int64_t slot_views = 0, slot_gathers = 0;  ///< 复用真实根投影的视图和按编号收集批数，图重放始终按编号收集。
    int64_t graph_batches = 0, graph_rows = 0, graph_padding = 0;  ///< 真实根后缀重放批数、有效行和额外填充行。
    int64_t graph_encoded = 0, graph_roots = 0, graph_segment_prefixes = 0;  ///< 精确行数重放的编码、起段与新段后缀行。
    int graph_max_rows = 0, graph_max_groups = 0;  ///< 真实根后缀重放的行数和段内组数上限，未启用时为 0。
    int graph_exact_rows = 0;  ///< 其他三类重放的行数上限。超过上限就按实际形状直接前向。
    double graph_setup_ms = 0;  ///< 本任务录制耗时，计入请求总耗时。
    std::string graph_fallback;  ///< 请求了重放却未启用时的原因。
    std::map<int64_t,int64_t> leaf_depths;  ///< 段内深度 -> 实际读出的棋盘数，含真实根和段根。
};

struct InferenceOptions {
    bool profile = false;  ///< 分项计时会同步设备，只供诊断。
    bool cuda_graphs = false;  ///< 仅复用真实根投影的模式可启用。
    int64_t forward_reserve_bytes = kDefaultForwardReserve;  ///< 非负，固定池和图工作区外的前向预留。
};

/// 一次采集任务独占模型的推理上下文。调用方保持模型、设备、权重稳定，所有方法串行。
/// 每次合批每槽至多一行。输出均为模型设备上的 FP32，序列维为 1，行序与请求一致。
/// 对象析构释放整池；只读整数句柄不延长张量寿命。
class SearchInference {
public:
    /// board_size 为正奇数，槽数、预算和单段动作上限 max_prefix_length 均为正，非法时抛
    /// std::invalid_argument。整树可跨越任意多个段。CUDA 在固定池分配前检查前向和运行余量，
    /// 放不下则按 cache_budget() 记录的原因退回完整前缀。profile 仅用于分项计时。
    /// cuda_graphs 用于 RootProjection 和 Branch。任务持有录制用的固定输入、输出和工作区，析构时一并释放。
    /// 录制期间独占设备执行。CPU 或余量不足时改用普通前向，原因记录在 stats().graph_fallback。
    SearchInference(PolicyValueModel& model, int board_size, int slots, int max_budget, int max_prefix_length,
                    CacheMode mode, InferenceOptions options = {});
    ~SearchInference();
    SearchInference(const SearchInference&) = delete;
    SearchInference& operator=(const SearchInference&) = delete;

    /// 对缓存未命中的观测合批编码。同步借用 FP32 [B,18,N,N]，返回设备 FP32 [B,N²+1,D]。
    /// 空批、形状或类型错误时抛 invalid_argument。
    torch::Tensor encode(const torch::Tensor& observations);
    /// encode 输出中的一行 FP32 [N²+1,D] 净字节数，供首次前向前核算缓存容量。
    int64_t encoded_row_bytes() const {
        return (int64_t{side_} * side_ + 1) * model_.config().width * sizeof(float);
    }
    /// 建立真实根，同槽换根使旧句柄失效。同步借用本任务 encode 得到的 memory，行与 slots 对应。
    /// 无效槽号、重复槽、形状或类型错误时抛 invalid_argument。
    InferenceRoots prepare_encoded(std::span<const int> slots, const torch::Tensor& memory);
    /// 每行携带有效真实根句柄、段内后缀及对应的整树祖先编号。
    /// 起段传空后缀。每批同为起段、真实根后缀或边界后缀。调用方保证 memory 行与该段对齐及落子合法。
    /// 编号可跳过棋规终局。过期句柄、同槽多行、祖先链或已缓存动作不符、重复编号在解码前抛 invalid_argument。
    ModelOutput evaluate_segment(std::span<const BranchInput> leaves, const torch::Tensor& memory);
    const InferenceStats& stats() const { return stats_; }
    /// 独立核对用。复制当前根的已写入节点至 CPU，不改变命中或计数。
    /// 完整重算、失效句柄、终局空号或未写入的节点均抛 invalid_argument。
    CachedGroup snapshot(InferenceRoot root, int64_t node) const;
    /// 实走或弃局时使该根失效，保留物理槽位供下一个根使用。
    void release(InferenceRoot root);
    int64_t prepared_roots() const { return prepared_; }
    const CacheBudget& cache_budget() const { return budget_; }
    int64_t cache_bytes() const { return budget_.allocated(); }
private:
    struct DecodeIndices;
    struct DecodedRows;
    struct BatchGraph;
    void prepare_graphs();
    DecodedRows run_network(const torch::Tensor& memory, const DecodeIndices& index, const torch::Tensor& cross,
                            InferenceStats& stats, bool profile);
    void check(InferenceRoot root) const;
    ModelOutput decode_batch(std::span<const int> slots, std::span<const BranchInput> leaves,
                             const torch::Tensor& memory);
    torch::Tensor project(const torch::Tensor& memory);
    PolicyValueModel& model_;
    int side_, slots_, depth_;
    int64_t capacity_;
    uint64_t task_;
    std::vector<uint64_t> generations_;
    std::vector<int64_t> next_;
    int64_t prepared_ = 0;
    PositionTable positions_;
    CacheBudget budget_;
    torch::Tensor self_kv_, z_, cross_kv_, rows_;
    bool profile_;
    InferenceStats stats_;
    std::vector<std::unique_ptr<BatchGraph>> graphs_;
    // 节点号至多为 int 类型的预算。段根指向自身，未写入的位置不能作为祖先。
    struct PrefixLink { int parent = -1, action = -1; };
    std::vector<std::vector<PrefixLink>> prefixes_;
};

}  // namespace xiaqi
