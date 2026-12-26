#include "selfplay/encoder_cache.h"
#include "go_observation/root_observation.h"
#include <ATen/DeviceAccelerator.h>
#include <algorithm>
#include <utility>

namespace xiaqi {
void EncoderCacheOptions::validate() const {
    if (bytes < 0) throw std::invalid_argument("encoder_cache_bytes must be nonnegative");
    if (forward_reserve_bytes < 0) throw std::invalid_argument("forward_reserve_bytes must be nonnegative");
}

int64_t EncoderCacheOptions::cuda_limit(int64_t free_bytes) const {
    const auto usable = std::max<int64_t>(0,free_bytes - (2LL << 30));
    return std::min(bytes,std::max<int64_t>(0,usable - forward_reserve_bytes));
}

static CacheMemory cache_memory(torch::Device device) {
    const auto free = at::accelerator::getMemoryInfo(device.index()).first;
    const auto stats = at::accelerator::getDeviceStats(device.index());
    return {static_cast<int64_t>(free),stats.allocated_bytes[0].current,stats.reserved_bytes[0].current};
}

EncoderInput::EncoderInput(const torch::Tensor& obs) {
    observation_board_size(obs);
    observation_ = obs.detach().contiguous().clone();
    key_.assign(static_cast<const char*>(observation_.const_data_ptr()),observation_.nbytes());
}

EncoderCache::EncoderCache(SearchInference& inference, torch::Device device, int games, EncoderCacheOptions options)
    : inference_(inference), options_(options) {
    options.validate();
    if (games < 1) throw std::invalid_argument("invalid game count");
    games_.resize(games);
    stats_.slots = games;
    stats_.configured_bytes = options.bytes;
    stats_.row_bytes = inference.encoded_row_bytes();
    stats_.limit = options.bytes;
    if (device.is_cuda() && options.bytes > 0) {
        stats_.before_release = cache_memory(device);
        stats_.limit = options.cuda_limit(stats_.before_release->free);
        if (stats_.limit < options.bytes && options.bytes / games >= stats_.row_bytes) {
            // 训练留下的闲置块可能仍由分配器持有。只采用归还后实测的空闲量。
            at::accelerator::emptyCache();
            stats_.after_release = cache_memory(device);
            stats_.limit = options.cuda_limit(stats_.after_release->free);
        }
    }
    stats_.rows_per_slot = stats_.limit / games / stats_.row_bytes;
}

torch::Tensor EncoderCache::lookup(int slot, const Anchor& input, EncoderUse use) {
    if (slot < 0 || size_t(slot) >= games_.size() || !input)
        throw std::invalid_argument("invalid encoder cache slot or input");
    auto& game = games_[slot];
    if (game.pending) throw std::logic_error("encoder request already pending");
    const bool new_move = use == EncoderUse::NewMove;
    if (options_.trace) {
        if (new_move) game.trace.push_back(-1);
        auto [it, inserted] = game.ids.try_emplace(input->key_,int(game.ids.size()));
        game.trace.push_back(it->second);
    }
    ++stats_.requests;
    if (use == EncoderUse::Segment) ++stats_.boundary_requests;
    auto hit = std::ranges::find_if(game.entries,[&](const Entry& e) {
        return e.input == input || e.input->key_ == input->key_;
    });
    if (hit == game.entries.end()) {
        game.pending = input;
        game.pin_pending = new_move;
        return {};
    }
    ++stats_.hits;
    if (use == EncoderUse::Segment) ++stats_.boundary_hits;
    hit->pinned |= new_move;
    if (options_.lru) game.entries.splice(game.entries.end(),game.entries,hit);
    return hit->memory;
}

void EncoderCache::store(Game& game, const torch::Tensor& row) {
    auto input = std::exchange(game.pending,{});
    const auto bytes = int64_t(row.nbytes());
    const auto capacity = size_t(stats_.rows_per_slot);
    if (!capacity) return;
    auto& entries = game.entries;
    if (entries.size() == capacity) {
        auto victim = std::ranges::find(entries,false,&Entry::pinned);
        if (victim == entries.end()) return;
        entries.erase(victim);
        ++stats_.evictions;
        stats_.live -= bytes;
    }
    entries.push_back({std::move(input),row.clone(),game.pin_pending});
    stats_.live += bytes;
    stats_.peak = std::max(stats_.peak,stats_.live);
}

torch::Tensor EncoderCache::encode_pending(std::span<const int> slots) {
    if (slots.empty()) throw std::invalid_argument("empty encoder batch");
    std::vector<bool> seen(games_.size());
    std::vector<torch::Tensor> observations;
    for (int slot : slots) {
        if (slot < 0 || size_t(slot) >= games_.size() || seen[slot] || !games_[slot].pending)
            throw std::invalid_argument("invalid, repeated or missing encoder request");
        seen[slot] = true;
        observations.push_back(games_[slot].pending->observation_);
    }
    auto encoded = inference_.encode(torch::stack(observations));
    if (encoded.nbytes() != slots.size() * stats_.row_bytes)
        throw std::logic_error("unexpected encoded row size");
    for (size_t i = 0; i < slots.size(); ++i) store(games_[slots[i]],encoded[i]);
    return encoded;
}

void EncoderCache::clear(Game& game) {
    for (const auto& e : game.entries) stats_.live -= e.memory.nbytes();
    game.entries.clear();
}
void EncoderCache::end_move(int slot) {
    auto& game = games_.at(slot);
    if (game.pending) throw std::logic_error("cannot end move during encoding");
    if (options_.across_moves) {
        for (auto& e : game.entries) e.pinned = false;
    } else clear(game);
}
std::vector<int> EncoderCache::end_game(int slot) {
    auto& game = games_.at(slot);
    if (game.pending) throw std::logic_error("cannot end game during encoding");
    clear(game);
    game.ids.clear();
    return std::exchange(game.trace,{});
}
}  // namespace xiaqi
