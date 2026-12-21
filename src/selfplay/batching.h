#pragma once

#include "selfplay/encoder_cache.h"
#include <chrono>
#include <functional>
#include <map>
#include <optional>

namespace xiaqi {

struct BatchingOptions {
    int encoder_batch_size = 32;       ///< 单次编码的最大行数。
    int decoder_batch_size = 32;       ///< 单次同类解码的最大行数。
    int encoder_batch_threshold = 4;   ///< 实际发批门槛不超过编码上限。
    int encoder_max_wait_rounds = 8;   ///< 最多让其他盘先推进的轮数，零表示当轮发出。
    /// 上限、门槛非正或等待为负时抛 invalid_argument。
    void validate() const;
    int encoder_trigger() const;  ///< 合并各尺寸配置后实际使用的门槛。
};

struct BatchingStats {
    int64_t rounds = 0;
    // 每次触发清空当时队列，可拆成多次物理前向。同轮命中多个条件时按以下顺序归类。
    int64_t initial = 0, threshold = 0, max_wait = 0, no_ready = 0;
    std::map<int64_t,int64_t> wait_rounds;  ///< 等待轮数 -> 实际发出的编码行数，含首批，不含缓存命中。
    double wait_ms = 0;  ///< profile 时累计每行入队至其物理批开始的主机时间。多行可重叠。
};

/// 与 SearchInference 的解码契约对应。只有同类请求才能一起解码。
enum class InferenceKind { RealRoot, RealPrefix, SegmentRoot, SegmentPrefix };
using DecodeBatch = std::function<void(InferenceKind, std::span<const int>, const torch::Tensor&)>;

/// 一次固定权重、固定盘面尺寸的任务独占的串行调度器。借用同一任务的缓存至析构。
/// 一槽一请求，未解码的盘必须保留原棋局、真实根和待回填叶。中断时整组销毁，不再发批。
class InferenceBatches {
public:
    /// 配置不合法时抛 invalid_argument。profile 仅控制主机等待计时。
    InferenceBatches(EncoderCache& cache, BatchingOptions options, bool profile = false);
    InferenceBatches(const InferenceBatches&) = delete;
    InferenceBatches& operator=(const InferenceBatches&) = delete;
    /// 此槽是否已提交尚未解码的请求。无效槽抛 out_of_range。
    bool pending(int slot) const { return slots_.at(slot).kind.has_value(); }
    /// 为本轮可推进的盘各提交一次。input 为本次解码所属段的起点，缓存未命中时保留至编码。
    /// 重复提交抛 logic_error，槽号无效抛 out_of_range，其他输入错误同 EncoderCache::lookup。
    void submit(int slot, InferenceKind kind, const Anchor& input);
    /// 每轮收齐后调用一次。先按 FIFO 分批编码，再将就绪行分组同步交给 decode。
    /// 回调只在本次调用内借用槽号与按相同顺序排列的设备 FP32 H₀[B,N²+1,D]，不得重入。
    /// 未就绪的请求留到下轮。推理或回调异常向外传播，调用方须结束任务。
    void dispatch(const DecodeBatch& decode);
    const BatchingStats& stats() const { return stats_; }  ///< 借用至调度器析构，按任务累计。
    size_t queued() const { return waiting_.size(); }  ///< 两轮之间尚未编码的行数。
private:
    using Clock = std::chrono::steady_clock;
    struct Slot {
        std::optional<InferenceKind> kind;
        torch::Tensor memory;
        int64_t arrival = 0;
        Clock::time_point enqueued;
    };
    void dispatch_encoder();
    EncoderCache& cache_;
    BatchingOptions options_;
    bool profile_;
    std::vector<Slot> slots_;
    std::vector<int> waiting_;
    BatchingStats stats_;
};

}  // namespace xiaqi
