#include "model/cache_budget.h"
#include <ATen/DeviceAccelerator.h>
#include <algorithm>
#include <limits>

namespace xiaqi {

CacheMemory cache_memory(torch::Device device) {
    const auto free = at::accelerator::getMemoryInfo(device.index()).first;
    const auto stats = at::accelerator::getDeviceStats(device.index());
    return {static_cast<int64_t>(free),stats.allocated_bytes[0].current,stats.reserved_bytes[0].current};
}

int64_t cache_allowance(int64_t free_bytes, int64_t forward_reserve_bytes) {
    const auto usable = std::max<int64_t>(0,free_bytes - (2LL << 30));
    return std::max<int64_t>(0,usable - forward_reserve_bytes);
}

void CacheBudget::fallback(std::string reason) {
    actual = CacheMode::FullPrefix;
    self_kv = z = root_kv = 0;
    fallback_reason = std::move(reason);
}

CacheBudget plan_cache(const ModelConfig& c, int64_t actions, int64_t slots, int64_t capacity,
                       CacheMode requested, torch::Device device, int64_t forward_reserve) {
    if (forward_reserve < 0 || actions < 1 || slots < 1 || capacity < 1)
        throw std::invalid_argument("invalid inference cache dimensions or forward reserve");
    CacheBudget plan;
    plan.requested = plan.actual = requested;
    plan.forward_reserve = forward_reserve;
    if (requested == CacheMode::FullPrefix) return plan;
    if (requested != CacheMode::RootProjection && requested != CacheMode::Branch)
        throw std::invalid_argument("invalid inference cache mode");

    auto count = [&](std::initializer_list<int64_t> dims) {
        int64_t bytes = sizeof(float);
        for (auto n : dims) {
            if (bytes > (std::numeric_limits<int64_t>::max()-plan.required)/n)
                throw std::overflow_error("inference cache too large");
            bytes *= n;
        }
        plan.required += bytes;
        return bytes;
    };
    plan.root_kv = count({slots,c.dynamics_layers,2,actions,c.width});
    if (requested == CacheMode::Branch) {
        plan.self_kv = count({slots,capacity,c.dynamics_layers,2,c.latent_tokens,c.width});
        plan.z = count({slots,capacity,c.latent_tokens,c.width});
    }
    if (device.is_cuda()) {
        plan.before_release = cache_memory(device);
        if (cache_allowance(plan.before_release->free,forward_reserve) < plan.required) {
            at::accelerator::emptyCache();
            plan.after_release = cache_memory(device);
            if (cache_allowance(plan.after_release->free,forward_reserve) < plan.required)
                plan.fallback("insufficient_free_memory");
        }
    }
    return plan;
}

}  // namespace xiaqi
