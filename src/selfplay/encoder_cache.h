#pragma once

#include "model/search_inference.h"
#include <list>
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
};
struct EncoderCacheStats {
    int64_t limit = 0, live = 0, peak = 0, requests = 0, hits = 0;
    int64_t boundary_requests = 0, boundary_hits = 0, evictions = 0;
};

/// 一份固定权重任务独占的逐盘缓存。每盘独立分额，所有调用在同一执行线程。
class EncoderCache {
public:
    EncoderCache(SearchInference& inference, torch::Device device, int games, EncoderCacheOptions options);
    /// 每盘至多一行，slots 与 anchors 同序，尺寸须匹配本任务。返回独立合批 H0[B,N²+1,D]。
    /// real_anchor 表示这些行以真实根为段起点，new_move 标记新手并保护其根。
    /// 存储不足时旁路，异常后由调用方结束任务。
    torch::Tensor resolve(std::span<const int> slots, std::span<const Anchor> anchors, bool real_anchor, bool new_move);
    /// 结束本手，解除真实根保护，按配置释放手内条目。
    void end_move(int slot);
    /// 完局后释放该盘的全部条目和键，返回可选影子轨迹。-1 分手，其后非负数为盘内输入 ID。
    std::vector<int> end_game(int slot);
    const EncoderCacheStats& stats() const { return stats_; }
private:
    struct Entry { Anchor input; torch::Tensor memory; bool pinned; };
    struct Game {
        std::list<Entry> entries;
        std::unordered_map<std::string,int> ids;
        std::vector<int> trace;
    };
    void clear(Game& game);
    SearchInference& inference_;
    EncoderCacheOptions options_;
    EncoderCacheStats stats_;
    std::vector<Game> games_;
    int64_t quota_;
};
}  // namespace xiaqi
