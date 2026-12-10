#pragma once

#include "model/search_inference.h"
#include "search_move/search_move.h"

namespace xiaqi {

struct SelfPlayOptions {
    SelfPlaySearchOptions search{.max_depth=5};
    GoRules rules;
    int parallel_games = 32;
    bool use_kv_cache = true;
    void validate() const;
};

/// 单盘完整前缀预测器。借用 model 至本手叶回调释放，期间保持模型权重/设备稳定并串行使用。
RootEvaluator model_root_evaluator(MuZeroModel& model);

struct FinishedGame {
    uint64_t local_id;
    GameRecord record;  ///< 尚待 PostgreSQL 分配 game_id 的完整棋谱。
    int fast_moves, slow_moves;  ///< 混合预算下该盘两类手数；固定模式均为零。
};

using OnFinishedGame = std::function<void(FinishedGame)>;

/// 一次固定权重的采集。模型、随机种子源均由执行线程独占至析构。
/// first_id 起的 games 个进程内编号由调用者预留。每槽每批至多一个根或叶。
class SelfPlay {
public:
    SelfPlay(MuZeroModel& model, SelfPlayOptions options, int games, int64_t model_step,
             uint64_t first_id, std::mt19937_64& seeds);
    /// 执行一个根批或叶批，逐盘同步交付所有权。后续行失败时已交付的完局仍有效。
    /// 回调和模型异常向外传播，此时调用方结束本任务。返回后可查询、保存或销毁任务。
    void advance(const OnFinishedGame& on_game);
    int completed() const { return completed_; }
    int64_t simulations() const { return simulations_; }  ///< 已实走棋手对应的根回传总数。
    int64_t prepared_roots() const { return inference_.prepared_roots(); }
    int64_t cache_bytes() const { return inference_.cache_bytes(); }
    std::vector<uint64_t> active_ids() const;
private:
    struct Game {
        Game(GoRules rules, uint64_t id, uint64_t seed) : env(rules), id(id), rng(seed) {}
        GoEnv env;
        uint64_t id;
        std::mt19937_64 rng, move_rng;
        std::unique_ptr<SearchTree> tree;
        InferenceRoot root{};
        LeafRequest pending;
        std::vector<RecordedMove> moves;
        int fast = 0, slow = 0;
    };
    void select_or_play(int slot, const OnFinishedGame& on_game);
    SelfPlayOptions options_;
    int requested_, started_ = 0, completed_ = 0;
    int64_t step_, simulations_ = 0;
    uint64_t first_id_;
    std::mt19937_64& seeds_;
    SearchInference inference_;
    std::vector<std::optional<Game>> games_;
};

}  // namespace xiaqi
