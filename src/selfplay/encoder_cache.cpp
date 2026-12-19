#include "selfplay/encoder_cache.h"
#include "go_observation/root_observation.h"
#include "mcts/search_tree.h"
#include <ATen/DeviceAccelerator.h>
#include <algorithm>
#include <utility>

namespace xiaqi {
void EncoderCacheOptions::validate() const {
    if (bytes < 0 || forward_reserve_bytes < 0)
        throw std::invalid_argument("invalid encoder cache budget");
}
EncoderInput::EncoderInput(const torch::Tensor& obs) {
    if (obs.device() != torch::kCPU || obs.scalar_type() != torch::kFloat32 ||
        obs.sizes() != at::IntArrayRef{kObservationChannels,kSearchBoard.side(),kSearchBoard.side()})
        throw std::invalid_argument("invalid encoder observation");
    observation_ = obs.detach().contiguous().clone();
    key_.assign(static_cast<const char*>(observation_.const_data_ptr()),observation_.nbytes());
}

EncoderCache::EncoderCache(SearchInference& inference, torch::Device device, int games, EncoderCacheOptions options)
    : inference_(inference), options_(options) {
    options.validate();
    if (games < 1) throw std::invalid_argument("invalid game count");
    games_.resize(games);
    stats_.limit = options.bytes;
    if (device.is_cuda()) {
        const auto free = int64_t(at::accelerator::getMemoryInfo(device.index()).first);
        const auto usable = std::max<int64_t>(0,free - (2LL<<30));
        stats_.limit = std::min(stats_.limit,std::max<int64_t>(0,usable-options.forward_reserve_bytes));
    }
    quota_ = stats_.limit / games;
}

torch::Tensor EncoderCache::resolve(std::span<const int> slots, std::span<const Anchor> anchors,
                                    bool real_anchor, bool new_move) {
    if (slots.empty() || slots.size() != anchors.size() || (new_move && !real_anchor))
        throw std::invalid_argument("invalid encoder batch");
    std::vector<size_t> misses;
    std::vector<torch::Tensor> observations, rows(slots.size());
    std::vector<bool> seen(games_.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] < 0 || size_t(slots[i]) >= games_.size() || seen[slots[i]] || !anchors[i])
            throw std::invalid_argument("invalid or repeated encoder cache slot");
        seen[slots[i]] = true;
        auto& game = games_[slots[i]];
        if (options_.trace) {
            if (new_move) game.trace.push_back(-1);
            auto [it, inserted] = game.ids.try_emplace(anchors[i]->key_,int(game.ids.size()));
            game.trace.push_back(it->second);
        }
        ++stats_.requests;
        if (!real_anchor) ++stats_.boundary_requests;
        auto hit = std::ranges::find_if(game.entries,[&](const Entry& e) {
            return e.input == anchors[i] || e.input->key_ == anchors[i]->key_;
        });
        if (hit == game.entries.end()) {
            misses.push_back(i);
            observations.push_back(anchors[i]->observation_);
        } else {
            ++stats_.hits;
            if (!real_anchor) ++stats_.boundary_hits;
            rows[i] = hit->memory;
            hit->pinned |= new_move;
            if (options_.lru) game.entries.splice(game.entries.end(),game.entries,hit);
        }
    }
    if (!misses.empty()) {
        auto encoded = inference_.encode(torch::stack(observations));
        for (size_t j = 0; j < misses.size(); ++j) {
            size_t i = misses[j];
            auto& entries = games_[slots[i]].entries;
            rows[i] = encoded[j];
            const auto bytes = int64_t(rows[i].nbytes());
            const auto capacity = size_t(quota_ / bytes);
            if (!capacity) continue;
            if (entries.size() == capacity) {
                auto victim = std::ranges::find(entries,false,&Entry::pinned);
                if (victim == entries.end()) continue;
                entries.erase(victim);
                ++stats_.evictions;
                stats_.live -= bytes;
            }
            entries.push_back({anchors[i],rows[i].clone(),new_move});
            stats_.live += bytes;
            stats_.peak = std::max(stats_.peak,stats_.live);
        }
    }
    return torch::stack(rows);
}

void EncoderCache::clear(Game& game) {
    for (const auto& e : game.entries) stats_.live -= e.memory.nbytes();
    game.entries.clear();
}
void EncoderCache::end_move(int slot) {
    auto& game = games_.at(slot);
    if (options_.across_moves) {
        for (auto& e : game.entries) e.pinned = false;
    } else clear(game);
}
std::vector<int> EncoderCache::end_game(int slot) {
    auto& game = games_.at(slot);
    clear(game);
    game.ids.clear();
    return std::exchange(game.trace,{});
}
}  // namespace xiaqi
