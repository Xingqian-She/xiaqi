#include "engine/protocol.h"
#include <catch2/catch_test_macros.hpp>

namespace xiaqi::engine {

TEST_CASE("board overrides start from common selfplay fields even when the default board has overrides") {
    // 将默认尺寸放在两池之间，核对配置与声明顺序无关。只解析，不创建模型或启动采棋。
    const auto settings = read_settings(Json::parse(R"({
        "engine": {"device":"cpu", "seed":42},
        "model": {"width":32, "heads":4, "ffn_width":64, "representation_layers":2, "dynamics_layers":2,
                  "prediction_layers":2, "latent_tokens":2, "value_hidden_dim":16},
        "optimizer": {},
        "training": {"batch_size":4, "mini_batch_size":2, "unroll":2},
        "pools": [
            {"board_size":13, "target_windows":8, "min_train_windows":4},
            {"board_size":19, "target_windows":8, "min_train_windows":4},
            {"board_size":9, "target_windows":8, "min_train_windows":4}
        ],
        "selfplay": {
            "board_size":19, "parallel_games":6, "fixed_budget":12,
            "inference_cache":"root_projection", "board_impl":"fast",
            "encoder_batch_size":5, "decoder_batch_size":3, "encoder_batch_threshold":4, "encoder_max_wait_rounds":6,
            "temperature":1, "temperature_end":0.5, "resign_turns":4, "max_depth":7, "segment_length":3,
            "by_size": {
                "19": {
                    "komi":6.5, "max_moves":500, "parallel_games":2, "encoder_batch_size":2, "decoder_batch_size":1,
                    "budget_mode":"mixed", "fast_budget":2, "slow_budget":8, "slow_probability":0.75,
                    "max_depth":3, "segment_length":1, "temperature":0.25, "temperature_end":0,
                    "root_noise_fraction":0.5, "root_noise_concentration":5,
                    "resign_enabled":true, "resign_threshold":-0.5, "resign_disable_probability":0.25,
                    "encoder_cache_bytes":8192, "forward_reserve_bytes":1024, "cache_across_moves":true,
                    "cache_lru":true, "trace_encoder":true, "profile_search":true, "use_kv_cache":false
                },
                "13": {"fixed_budget":14, "resign_turns":2, "encoder_batch_threshold":1, "encoder_max_wait_rounds":0,
                       "board_impl":"reference", "mcts_selection":"ranked_root"}
            }
        }
    })"));
    const auto& large = settings.selfplay_for(settings.default_size);
    CHECK(large.rules.board_size.side() == 19);
    CHECK(large.rules.komi == 6.5);
    CHECK(large.rules.max_moves == 500);
    CHECK(large.parallel_games == 2);
    CHECK(large.batching.encoder_batch_size == 2);
    CHECK(large.batching.decoder_batch_size == 1);
    CHECK(large.batching.encoder_batch_threshold == 4);
    CHECK(large.batching.encoder_trigger() == 2);
    CHECK(large.batching.encoder_max_wait_rounds == 6);
    CHECK(large.search.budget_mode == SearchBudgetMode::Mixed);
    CHECK(large.search.fast_budget == 2);
    CHECK(large.search.slow_budget == 8);
    CHECK(large.search.slow_probability == 0.75);
    CHECK(settings.training.min_policy_visits == 8);
    CHECK(large.search.max_depth == 3);
    CHECK(large.search.segment_length == 1);
    CHECK(large.search.temperature == 0.25);
    CHECK(large.search.temperature_end == 0);
    CHECK(large.search.noise_fraction == 0.5);
    CHECK(large.search.noise_concentration == 5);
    CHECK(large.resignation.enabled);
    CHECK(large.resignation.threshold == -0.5);
    CHECK(large.resignation.disable_probability == 0.25);
    CHECK(large.resignation.turns == 4);
    CHECK(large.encoder_cache.bytes == 8192);
    CHECK(large.encoder_cache.forward_reserve_bytes == 1024);
    CHECK(large.encoder_cache.across_moves);
    CHECK(large.encoder_cache.lru);
    CHECK(large.encoder_cache.trace);
    CHECK(large.profile);
    CHECK(large.inference_cache == CacheMode::FullPrefix);
    CHECK(large.board_impl == BoardImpl::Fast);

    const auto& middle = settings.selfplay_for(BoardSize{13});
    CHECK(middle.inference_cache == CacheMode::RootProjection);
    CHECK(middle.board_impl == BoardImpl::Reference);
    CHECK(middle.mcts_selection == MctsSelection::RankedRoot);
    CHECK(middle.batching.encoder_trigger() == 1);
    CHECK(middle.batching.encoder_max_wait_rounds == 0);
    CHECK(middle.search.fixed_budget == 14);
    CHECK(middle.resignation.turns == 2);
    CHECK(middle.search.temperature_end == 0.5);
    CHECK(middle.search.segment_length == 3);
    const auto& small = settings.selfplay_for(kBoard9);
    CHECK(small.mcts_selection == MctsSelection::Full);
    CHECK(small.inference_cache == CacheMode::RootProjection);
    CHECK(effective_settings(settings).at("by_size").at("13").at("inference_cache") == "root_projection");
    CHECK(small.rules.max_moves == 163);
    CHECK(small.parallel_games == 6);
    CHECK(small.batching.encoder_batch_size == 5);
    CHECK(small.batching.decoder_batch_size == 3);
    CHECK(small.batching.encoder_trigger() == 4);
    CHECK(small.batching.encoder_max_wait_rounds == 6);
    CHECK(small.search.fixed_budget == 12);
    CHECK(small.search.max_depth == 7);
    CHECK(small.search.budget_mode == SearchBudgetMode::Fixed);
    CHECK(small.resignation.turns == 4);
    CHECK_THROWS_AS(settings.selfplay_for(BoardSize{11}), FieldError);
}

}  // namespace xiaqi::engine
