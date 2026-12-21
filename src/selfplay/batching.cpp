#include "selfplay/batching.h"
#include <algorithm>
#include <array>

namespace xiaqi {
void BatchingOptions::validate() const {
    if (encoder_batch_size < 1) throw std::invalid_argument("encoder_batch_size must be positive");
    if (decoder_batch_size < 1) throw std::invalid_argument("decoder_batch_size must be positive");
    if (encoder_batch_threshold < 1) throw std::invalid_argument("encoder_batch_threshold must be positive");
    if (encoder_max_wait_rounds < 0) throw std::invalid_argument("encoder_max_wait_rounds must be nonnegative");
}

int BatchingOptions::encoder_trigger() const {
    return std::min(encoder_batch_threshold,encoder_batch_size);
}

InferenceBatches::InferenceBatches(EncoderCache& cache, BatchingOptions options, bool profile)
    : cache_(cache), options_(options), profile_(profile), slots_(cache.slots()) {
    options_.validate();
}

void InferenceBatches::submit(int slot, InferenceKind kind, const Anchor& input) {
    auto& row = slots_.at(slot);
    if (row.kind) throw std::logic_error("slot already submitted");
    EncoderUse use = EncoderUse::Segment;
    if (kind == InferenceKind::RealRoot) use = EncoderUse::NewMove;
    if (kind == InferenceKind::RealPrefix) use = EncoderUse::RealPrefix;
    row.memory = cache_.lookup(slot,input,use);
    row.kind = kind;
    if (!row.memory.defined()) {
        row.arrival = stats_.rounds;
        if (profile_) row.enqueued = Clock::now();
        waiting_.push_back(slot);
    }
}

void InferenceBatches::dispatch_encoder() {
    if (waiting_.empty()) return;
    if (stats_.rounds == 0) ++stats_.initial;
    else if (waiting_.size() >= size_t(options_.encoder_trigger())) ++stats_.threshold;
    else if (stats_.rounds - slots_[waiting_.front()].arrival >= options_.encoder_max_wait_rounds) ++stats_.max_wait;
    else if (std::ranges::none_of(slots_, [](const Slot& row) { return row.memory.defined(); })) ++stats_.no_ready;
    else return;

    // 首轮必须先算完所有开局。后续每次触发也一次处理完当前队列，不让余数再等一轮。
    auto rest = std::span<const int>(waiting_);
    while (!rest.empty()) {
        auto batch = rest.first(std::min<size_t>(rest.size(),options_.encoder_batch_size));
        const auto start = profile_ ? Clock::now() : Clock::time_point{};
        auto encoded = cache_.encode_pending(batch);
        for (size_t i = 0; i < batch.size(); ++i) {
            auto& row = slots_[batch[i]];
            row.memory = encoded[i];
            ++stats_.wait_rounds[stats_.rounds - row.arrival];
            if (profile_) stats_.wait_ms += std::chrono::duration<double,std::milli>(start-row.enqueued).count();
        }
        rest = rest.subspan(batch.size());
    }
    waiting_.clear();
}

void InferenceBatches::dispatch(const DecodeBatch& decode) {
    dispatch_encoder();
    std::array<std::vector<int>,4> ready;
    for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
        const auto& row = slots_[s];
        if (row.memory.defined()) ready.at(static_cast<size_t>(row.kind.value())).push_back(s);
    }
    for (size_t k = 0; k < ready.size(); ++k) {
        auto rest = std::span<const int>(ready[k]);
        while (!rest.empty()) {
            auto batch = rest.first(std::min<size_t>(rest.size(),options_.decoder_batch_size));
            std::vector<torch::Tensor> rows;
            for (int s : batch) rows.push_back(slots_[s].memory);
            decode(static_cast<InferenceKind>(k),batch,torch::stack(rows));
            for (int s : batch) slots_[s] = {};
            rest = rest.subspan(batch.size());
        }
    }
    ++stats_.rounds;
}
}  // namespace xiaqi
