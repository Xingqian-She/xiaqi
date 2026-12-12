#pragma once

#include "selfplay/encoder_cache.h"
#include "search_move/search_move.h"

namespace xiaqi {

struct ResignOptions {
    bool enabled = false;
    double threshold = -.95;
    int turns = 3;
    double disable_probability = .1;
    void validate() const;
};

/// 每局构造一次，独占双方的连续计数。observe 只在搜满的真实回合调用。
class Resignation {
public:
    Resignation(ResignOptions options, std::mt19937_64& game_rng);
    /// 接收当前方视角的搜索均值 [-1,1]，返回该方本回合是否认输。
    bool observe(Player player, double search_value);
private:
    ResignOptions options_;
    bool active_;
    std::array<int,2> counts_{};
};

struct SelfPlayOptions {
    SelfPlaySearchOptions search;
    GoRules rules;
    int parallel_games = 32;
    bool use_kv_cache = true;
    int inference_batch_size = 32;
    bool profile = false;
    EncoderCacheOptions encoder_cache;
    ResignOptions resignation;
    void validate() const;
};

/// 单盘完整前缀预测器。借用 model 至本手叶回调释放，期间保持模型权重/设备稳定并串行使用。
RootEvaluator model_root_evaluator(MuZeroModel& model);

struct FinishedGame {
    uint64_t local_id;
    GameRecord record;  ///< 尚待 PostgreSQL 分配 game_id 的完整棋谱。
    int fast_moves, slow_moves;  ///< 混合预算下该盘两类手数；固定模式均为零。
    std::vector<int> encoder_trace;  ///< 仅诊断模式交付，-1 表示一手开始。
};

using OnFinishedGame = std::function<void(FinishedGame)>;

/// 一次固定权重的采集。模型、随机种子源均由执行线程独占至析构。
/// first_id 起的 games 个进程内编号由调用者预留。每槽每批至多一个根或叶。
class SelfPlay {
public:
    /// 可选 probe_roots 为每盘提供独立非终局起点；各搜一手即完成，只计量、无完局交付。
    SelfPlay(MuZeroModel& model, SelfPlayOptions options, int games, int64_t model_step,
             uint64_t first_id, std::mt19937_64& seeds, std::vector<GoEnv> probe_roots = {});
    /// 每盘推进至多一个推理请求，按段起点/后缀合批，同步交付完局。已交付的完局仍有效。
    /// 回调和模型异常向外传播，此时调用方结束本任务。返回后可查询、保存或销毁任务。
    void advance(const OnFinishedGame& on_game);
    int completed() const { return completed_; }
    int64_t simulations() const { return simulations_; }  ///< 已实走棋手对应的根回传总数。
    int64_t prepared_roots() const { return inference_.prepared_roots(); }
    int64_t cache_bytes() const { return inference_.cache_bytes(); }
    /// 含真实根 H0 在内的驻留字节和复用次数。既有路径按其固定盘槽计数。
    EncoderCacheStats encoder_stats() const;
    const InferenceStats& inference_stats() const { return inference_.stats(); }
    const std::vector<int64_t>& backup_depths() const { return backup_depths_; }
    const RuleTiming& rule_timing() const { return rule_timing_; }
    std::vector<uint64_t> active_ids() const;
private:
    struct Game {
        Game(GoEnv start, uint64_t id, uint64_t seed, ResignOptions resign);
        GoEnv env;
        uint64_t id;
        std::mt19937_64 budget_rng, move_rng, noise_seeds;
        Resignation resignation;
        std::unique_ptr<SearchTree> tree;
        InferenceRoot root{};
        LeafRequest pending;
        RuleLeaf leaf;
        LeafNodes nodes;
        std::unordered_map<int64_t,Anchor> anchors;
        std::vector<RecordedMove> moves;
        int fast = 0, slow = 0;
    };
    void select_or_play(int slot, const OnFinishedGame& on_game);
    void roots(std::span<const int> slots, const OnFinishedGame& on_game);
    void leaves(std::span<const int> slots, const OnFinishedGame& on_game);
    SelfPlayOptions options_;
    int requested_, started_ = 0, completed_ = 0;
    int64_t step_, simulations_ = 0;
    uint64_t first_id_;
    std::mt19937_64& seeds_;
    SearchInference inference_;
    EncoderCache cache_;
    std::vector<std::optional<Game>> games_;
    std::vector<GoEnv> probe_roots_;
    std::vector<int64_t> backup_depths_;
    RuleTiming rule_timing_;
};

}  // namespace xiaqi
