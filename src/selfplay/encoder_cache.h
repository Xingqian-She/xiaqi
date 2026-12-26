#pragma once

#include "model/search_inference.h"
#include <list>
#include <optional>
#include <string>
#include <unordered_map>

namespace xiaqi {

/// 一个不可变的分段起点。复制 CPU FP32 [18,N,N] 与完整字节键，包含执子方和八帧。
/// 观测格式或棋盘尺寸不合法时抛 invalid_argument。
class EncoderInput {
public:
    explicit EncoderInput(const torch::Tensor& observation);
    EncoderInput(const EncoderInput&) = delete;
    EncoderInput& operator=(const EncoderInput&) = delete;
private:
    friend class EncoderCache;
    torch::Tensor observation_;
    std::string key_;
};
using Anchor = std::shared_ptr<const EncoderInput>;

struct EncoderCacheOptions {
    int64_t bytes = 256LL << 20;  ///< 非负字节上限，含所有盘真实根。按需分配，零关闭。
    int64_t forward_reserve_bytes = 1LL << 30;  ///< 非负。模型和 KV 驻留后，CUDA 再扣除此值与 2 GiB 运行余量。
    bool across_moves = false, lru = false, trace = false;
    /// 任一字节数为负时抛 invalid_argument。
    void validate() const;
    /// 已验证配置与设备实际空闲字节数给出的总额度。保留前向与运行余量，最低为零。
    int64_t cuda_limit(int64_t free_bytes) const;
};

/// 模型和分支 KV 就位后，同一 CUDA 设备的瞬时值，单位为字节。保留量包含已分配量。
struct CacheMemory {
    int64_t free, allocated, reserved;
};
struct EncoderCacheStats {
    int slots = 0;
    int64_t configured_bytes = 0, row_bytes = 0, rows_per_slot = 0;
    std::optional<CacheMemory> before_release, after_release;  ///< 仅启用 CUDA 缓存时测量，未回收则无后值。
    int64_t limit = 0, live = 0, peak = 0, requests = 0, hits = 0;
    int64_t boundary_requests = 0, boundary_hits = 0, evictions = 0;
};

/// 新手需要保护真实根；手内后缀复用真实根或某个搜索段的起点。
enum class EncoderUse { NewMove, RealPrefix, Segment };

/// 一份固定权重任务独占的逐盘缓存。每盘独立分额，所有调用在同一执行线程。
class EncoderCache {
public:
    /// 在推理上下文就位后构造。CUDA 额度不足时至多归还一次分配器闲置块并重测。
    /// games 为实际槽数。按槽均分后放不下一行时仍可推理，此任务不存储编码结果。
    EncoderCache(SearchInference& inference, torch::Device device, int games, EncoderCacheOptions options);
    int slots() const { return static_cast<int>(games_.size()); }  ///< 本任务固定的盘槽数。
    /// 每次请求调用一次，更新计数、可选轨迹及命中顺序。命中返回只读设备 FP32 H₀[N²+1,D]。
    /// 未命中返回未定义张量，持有同尺寸 input 至 encode_pending 或任务析构。每槽至多一项在途。
    /// 无效槽号或空输入抛 invalid_argument，已有在途请求抛 logic_error。
    torch::Tensor lookup(int slot, const Anchor& input, EncoderUse use);
    /// 同步编码非空、互异且均未命中的槽，按 slots 顺序返回设备 FP32 H₀[B,N²+1,D]。
    /// 清除相应在途请求，按各盘规则写入缓存，容量不足时旁路。无效批抛 invalid_argument。
    /// 推理或写回失败后调用方须结束任务。槽位在完成编码前不可换手或复用。
    torch::Tensor encode_pending(std::span<const int> slots);
    /// 结束本手，解除真实根保护，按配置释放手内条目。仍有在途请求抛 logic_error。
    void end_move(int slot);
    /// 完局后释放条目和键，返回可选影子轨迹。-1 分手，其后非负数为盘内输入 ID。仍有在途请求抛 logic_error。
    std::vector<int> end_game(int slot);
    const EncoderCacheStats& stats() const { return stats_; }
private:
    struct Entry { Anchor input; torch::Tensor memory; bool pinned; };
    struct Game {
        std::list<Entry> entries;
        Anchor pending;
        bool pin_pending = false;
        std::unordered_map<std::string,int> ids;
        std::vector<int> trace;
    };
    void store(Game& game, const torch::Tensor& row);
    void clear(Game& game);
    SearchInference& inference_;
    EncoderCacheOptions options_;
    EncoderCacheStats stats_;
    std::vector<Game> games_;
};
}  // namespace xiaqi
