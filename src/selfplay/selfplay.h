#pragma once

#include "selfplay/batching.h"
#include "selfplay/resignation.h"
#include "search_move/search_move.h"

namespace xiaqi {

struct SelfPlayOptions {
    SelfPlaySearchOptions search;
    GoRules rules{kBoard9};  ///< 一次任务共用一套规则。更换尺寸时整体构造 GoRules 以取得对应的默认手数上限。
    int parallel_games = 32;
    BoardImpl board_impl = BoardImpl::Reference;
    MctsSelection mcts_selection = MctsSelection::Full;
    CacheMode inference_cache = CacheMode::Branch;  ///< 申请模式，实际分配和回退见 encoder_stats().fixed。
    bool cuda_graphs = false;  ///< 复用真实根投影时可选。只重放前向，CPU 自动使用普通前向。
    BatchingOptions batching;
    bool profile = false;
    EncoderCacheOptions encoder_cache;
    ResignOptions resignation;
    /// 指定时仅名单中的请求内开局序号可以认输。名单须互异、合法，空名单使全员豁免。
    std::optional<std::vector<int>> resign_allowed;
    bool partial_round = false;  ///< 补采时允许本次所有盘都属于整轮样本。
    std::vector<int> review_games;  ///< 请求内从 0 起算的开局序号，须唯一、合法且少于总盘数。
    bool trial_resign = false;      ///< 全轮试算，不改变真实认输或消耗 RNG。
    void validate() const;
};

/// 单盘完整前缀预测器。借用 CPU float32 [18,N,N]，按本盘返回 N²+1 项策略。无效观测抛 invalid_argument。
/// 借用 model 至本手叶回调释放，期间保持模型权重/设备稳定并串行使用。
RootEvaluator model_root_evaluator(PolicyValueModel& model);

struct ActionReview {
    VisitedAction selected;
    double model_prior;           ///< 合法集上的先验，混入噪声前。
    float logit;                  ///< 根模型输出中该 ActionId 的 softmax 前分数。
    std::optional<double> noise;  ///< 真实噪声分量，未实际抽样时为空。
};

struct TurnReview {
    int64_t time_ms;  ///< 此真实根搜满时的 UTC Unix 毫秒。
    float root_value;     ///< 落子前执子方的模型初值。
    double search_value;  ///< 同一视角，按访问次数平均的胜负价值。
    int visits;
    std::optional<ActionReview> action;  ///< 认输回合无实走。
};

struct GameReview {
    int index;  ///< 请求内开局序号。
    std::vector<TurnReview> turns;  ///< 每手一条，认输额外附最后一次搜索。
    std::optional<ResignTrials> trials;
    bool exempt;
};

struct FinishedGame {
    uint64_t local_id;
    GameRecord record;  ///< 尚待 PostgreSQL 分配 game_id 的完整棋谱。
    int fast_moves, slow_moves;  ///< 混合预算下该盘两类手数；固定模式均为零。
    std::vector<int> encoder_trace;  ///< 仅诊断模式交付，-1 表示一手开始。
    std::optional<GameReview> review;  ///< 仅指定的棋局持有诊断快照。
};

using OnFinishedGame = std::function<void(FinishedGame)>;

/// 仅 profile=true 时累计 CPU 毫秒。replay 包含规则分项、试走副本重置和叶结果交接。
struct SearchTiming {
    RuleTiming rules;
    LegalStats root_actions;
    PlayCounts root_plays;
    double root_legal_ms = 0, select_ms = 0, replay_ms = 0, complete_ms = 0, finish_ms = 0;
};

/// 一次固定权重的采集。模型、随机种子源均由执行线程独占至析构。
/// first_id 起的 games 个进程内编号由调用者预留。每槽每批至多一个根或叶。
class SelfPlay {
public:
    /// 可选 probe_roots 为每盘提供与 options 同尺寸、同棋盘实现的非终局起点。不符或盘数错误抛 invalid_argument。
    /// 各搜一手即完成，只计量、无完局交付。
    SelfPlay(PolicyValueModel& model, SelfPlayOptions options, int games, int64_t model_step,
             uint64_t first_id, std::mt19937_64& seeds, std::vector<GoEnv> probe_roots = {});
    /// 一轮给每个可运行的盘一次根或叶推理机会。首批开局全部编码后才解码。
    /// 等待编码的盘保留原请求，其他盘继续推进，同步交付完局。已交付的完局仍有效。
    /// 回调和模型异常向外传播，此时调用方结束本任务。返回后可查询、保存或销毁任务。
    void advance(const OnFinishedGame& on_game);
    /// 只统计已完局，未请求试算时为空；借用至本任务析构。
    const std::optional<TrialReport>& trial_report() const { return report_; }
    /// 本次采集实际使用的配置，借用至任务析构。
    const SelfPlayOptions& options() const { return options_; }
    /// 已开始数减去完成数即当前在途数。
    int started() const { return started_; }
    int completed() const { return completed_; }
    int64_t simulations() const { return simulations_; }  ///< 已实走棋手对应的根回传总数。
    int64_t prepared_roots() const { return inference_.prepared_roots(); }
    int64_t cache_bytes() const { return inference_.cache_bytes(); }
    /// 含真实根 H0 在内的驻留字节和复用次数。
    EncoderCacheStats encoder_stats() const;
    /// 本任务调度累计值，借用至任务析构。queued_encodings 为轮末未算的未命中数，中止时直接舍弃。
    const BatchingStats& batching_stats() const { return batches_.stats(); }
    size_t queued_encodings() const { return batches_.queued(); }
    const InferenceStats& inference_stats() const { return inference_.stats(); }
    const std::vector<int64_t>& backup_depths() const { return backup_depths_; }
    /// 固定局面探测时按输入顺序逐根记录已完成的回传数，常规采棋为空。
    const std::vector<int64_t>& probe_backups() const { return probe_backups_; }
    /// 整树深度 -> 实际送交模型的新叶数，不含真实根、棋规终局和重复回传。
    const std::map<int64_t,int64_t>& new_leaves() const { return new_leaves_; }
    const SearchTiming& timing() const { return timing_; }
    std::vector<uint64_t> active_ids() const;
private:
    struct Game {
        Game(GoEnv start, uint64_t id, uint64_t seed, ResignOptions resign, std::optional<bool> eligible);
        GoEnv env;
        LeafReplay replay;
        uint64_t id;
        std::mt19937_64 budget_rng, move_rng, noise_seeds;
        Resignation resignation;
        ResignTrials trials;
        struct Review {
            RootPolicy policy;
            std::vector<float> logits;
            std::vector<TurnReview> turns;
        };
        std::unique_ptr<Review> review;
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
    void submit(int slot);
    void roots(std::span<const int> slots, const torch::Tensor& memory, const OnFinishedGame& on_game);
    void leaves(std::span<const int> slots, const torch::Tensor& memory, const OnFinishedGame& on_game);
    SelfPlayOptions options_;
    int requested_, started_ = 0, completed_ = 0;
    int64_t step_, simulations_ = 0;
    uint64_t first_id_;
    std::mt19937_64& seeds_;
    SearchInference inference_;
    EncoderCache cache_;
    InferenceBatches batches_;
    std::vector<std::optional<Game>> games_;
    std::vector<GoEnv> probe_roots_;
    std::vector<int64_t> backup_depths_;
    std::vector<int64_t> probe_backups_;
    std::map<int64_t,int64_t> new_leaves_;
    SearchTiming timing_;
    std::optional<TrialReport> report_;
};

}  // namespace xiaqi
