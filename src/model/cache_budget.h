#pragma once

#include "model/model.h"
#include <optional>
#include <string>

namespace xiaqi {

/// FullPrefix 完整重算，RootProjection 只保留真实根投影作测速对照，Branch 还保留逐节点 K/V 与 Z。
enum class CacheMode { FullPrefix, RootProjection, Branch };
inline constexpr int64_t kDefaultForwardReserve = 1LL << 30;

/// 同一 CUDA 设备的瞬时字节数。分配器保留量包含已分配量。
struct CacheMemory {
    int64_t free, allocated, reserved;
};

/// 查询实际空闲量和进程分配器状态，要求 CUDA 设备。
CacheMemory cache_memory(torch::Device device);
/// 正数或零的实际空闲字节扣除 2 GiB 运行余量和非负前向预留，结果最低为零。
int64_t cache_allowance(int64_t free_bytes, int64_t forward_reserve_bytes);

struct CacheBudget {
    CacheMode requested = CacheMode::FullPrefix, actual = CacheMode::FullPrefix;
    int64_t self_kv = 0, z = 0, root_kv = 0;  ///< 实际固定池净字节，不含另行按需分配的 H₀。
    int64_t required = 0, forward_reserve = 0;
    std::optional<CacheMemory> before_release, after_release;
    std::string fallback_reason;
    int64_t allocated() const { return self_kv + z + root_kv; }
    /// 放不下时退回完整前缀。保留原始请求、所需字节和测量值。
    void fallback(std::string reason);
};

/// 分配前按实际盘槽和每槽含根的节点数计算。规格已验证，维度为正，乘积超范围抛 overflow_error。
/// CUDA 额度不足先归还空闲块并重测，仅当固定池放不下时回退。CPU 不查询设备显存。
CacheBudget plan_cache(const ModelConfig& config, int64_t actions, int64_t slots, int64_t capacity,
                       CacheMode requested, torch::Device device, int64_t forward_reserve);

}  // namespace xiaqi
