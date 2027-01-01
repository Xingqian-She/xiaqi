#pragma once

#include "training/trainer.h"
#include "selfplay/selfplay.h"
#include "engine/game_json.h"
#include <map>

namespace xiaqi::engine {

struct Settings {
    ModelOrigin origin;
    ModelConfig model;
    AdamWSettings optimizer;
    StepOptions training;
    BoardSize default_size{kBoard9};  ///< 请求未选尺寸时使用，采棋不改变此值。
    std::vector<ReplayPoolSpec> pools;  ///< 按配置顺序，必含 default_size。
    std::map<int, SelfPlayOptions> selfplay_by_size;  ///< 每个已声明池一份生效配置，键为边长。
    /// 借用配置至 Settings 析构，未声明的尺寸抛 FieldError。请求内临时参数只能写入副本。
    const SelfPlayOptions& selfplay_for(BoardSize size) const;
    torch::Device device = torch::kCPU;
    int64_t seed = 0;
    int64_t selfplay_seed = 0;  ///< 只控制新盘的随机流，独立于模型初始化与训练采样。
};

/// 校验 engine/model/optimizer/training/selfplay 及互斥的单池 pool 或多池 pools，拒绝未知字段。
/// 单池绑定默认尺寸。多池尺寸不可重复，只有默认池须容纳默认训练 batch。
/// selfplay.board_size 缺省为 9。对每个池从该尺寸的默认规则开始，依次应用公共字段和
/// selfplay.by_size["N"] 覆盖项，逐份校验。覆盖项不得指定 board_size 或嵌套 by_size。
/// 同步借用配置，字段非法抛 invalid_argument。
Settings read_settings(const Json& config);
/// 使用配置解析的同一组名称，未知枚举抛 logic_error。前者报告请求值，实际缓存另见 fixed.actual。
Json implementation_fields(const SelfPlayOptions& options);
const char* cache_mode_name(CacheMode mode);
/// 从引擎实际使用的配置复制种子、模型宽度与 Python 所需的各池规则和采棋参数。by_size 键为十进制边长。
/// 不含单次采棋请求对认输和复盘的临时覆盖。供 --check 与 status 共用。
Json effective_settings(const Settings& settings);
/// 将 train.batches 按请求顺序解码。每项要求 board_size、batch_size、mini_batch_size，
/// 省略 unroll 时继承 training.unroll，省略 min_policy_visits 时按本池搜索预算推导。
/// 同步读取 settings，不修改默认值。未声明尺寸、类型错误或未知字段抛 invalid_argument。
/// 尺寸唯一性、容量和数值范围由 training_deficits 统一检查。
std::vector<PoolBatch> read_batches(const Json& batches, const Settings& settings);
/// 按每盘自身尺寸复用棋谱与窗口规则，按实走顺序返回每个落子前局面的 {ply,v,target}，均按当时执子方。
/// 同步借用模型并切到 eval，按正 batch_size 分块，不写经验池。零手返回空数组。
/// 非正批量抛 invalid_argument，非法棋谱沿用 replay_game 的异常。
Json value_probe(PolicyValueModel& model, const GameRecord& record, int64_t batch_size);
/// 复制池状态到协议字段。
Json pool_fields(ReplayBufferStatus status);
/// 全步与按序各池指标使用相同的 heads 结构，各自的 by_depth 从 ROOT 开始。
Json metric_fields(const TrainMetrics& metrics);
/// game_finished 的字段，local_game_id 在本引擎内唯一，game 中没有数据库主键。
/// 抽中时在 game 之外附带 review，子节点 v 为下一执子方视角，其余价值为落子方视角。
Json finished_fields(const FinishedGame& game);
/// 任务初始化时已确定的预算和容量，供首轮前通知与最终回执共用。未采样的显存字段省略。
Json encoder_budget_fields(const EncoderCacheStats& cache);
/// 同步借用尚未释放的采集上下文，复制完局、缓存、分批和回传统计。不读取设备释放后的显存。
Json collection_fields(const SelfPlay& collection);
/// 全轮自然完局和随机豁免子集各档的首次触发统计，turns 是实际使用的连续回合数。
Json trial_fields(const TrialReport& report, const ResignOptions& options);
/// 同步借用混排的已提交行。指定的 expected 尺寸未声明或任一行缺少整型 ID 时整条请求失败，不入池。
/// expected 非空时只接受该尺寸。按原顺序返回 accepted、duplicates 和 rejected，成功项写入对应池。
/// 绑定实验的引擎按每池生效规则核对贴目和手数上限。劫规则由统一复盘校验。
Json import_games(ReplayPools& pools, const Json& games, std::optional<BoardSize> expected, const Settings& settings);

}  // namespace xiaqi::engine
