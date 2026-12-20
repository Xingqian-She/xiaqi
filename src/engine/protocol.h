#pragma once

#include "training/trainer.h"
#include "selfplay/selfplay.h"
#include "engine/game_json.h"

namespace xiaqi::engine {

struct Settings {
    ModelOrigin origin;
    ModelConfig model;
    AdamWSettings optimizer;
    StepOptions training;
    SelfPlayOptions selfplay;
    std::vector<ReplayPoolSpec> pools;  ///< 按配置顺序，必含 selfplay.rules.board_size。
    torch::Device device = torch::kCPU;
    int64_t seed = 0;
    int64_t selfplay_seed = 0;  ///< 只控制新盘的随机流，独立于模型初始化与训练采样。
};

/// 校验 engine/model/optimizer/training/selfplay 及互斥的单池 pool 或多池 pools，拒绝未知字段。
/// 单池绑定采棋尺寸。多池尺寸不可重复，只有当前采棋尺寸的池须容纳训练 batch。策略门槛由采棋预算推导。
/// selfplay.board_size 缺省为 9。按本盘尺寸构造默认规则后应用显式贴目和手数上限。
/// 同步借用配置，字段非法抛 invalid_argument。
Settings read_settings(const Json& config);
/// 按每盘自身尺寸复用棋谱与窗口规则，按实走顺序返回每个落子前局面的 {ply,v,target}，均按当时执子方。
/// 同步借用模型并切到 eval，按正 batch_size 分块，不写经验池。零手返回空数组。
/// 非正批量抛 invalid_argument，非法棋谱沿用 replay_game 的异常。
Json value_probe(PolicyValueModel& model, const GameRecord& record, int64_t batch_size);
/// 复制池状态或完整的训练指标到协议字段。指标中的深度从 ROOT 开始。
Json pool_fields(ReplayBufferStatus status);
Json metric_fields(const TrainMetrics& metrics);
/// game_finished 的字段，local_game_id 在本引擎内唯一，game 中没有数据库主键。
/// 抽中时在 game 之外附带 review，子节点 v 为下一执子方视角，其余价值为落子方视角。
Json finished_fields(const FinishedGame& game);
/// 全轮自然完局和随机豁免子集各档的首次触发统计，turns 是实际使用的连续回合数。
Json trial_fields(const TrialReport& report, const ResignOptions& options);
/// 同步借用混排的已提交行。指定的 expected 尺寸未声明或任一行缺少整型 ID 时整条请求失败，不入池。
/// expected 非空时只接受该尺寸。按原顺序返回 accepted、duplicates 和 rejected，成功项写入对应池。
Json import_games(ReplayPools& pools, const Json& games, std::optional<BoardSize> expected);

}  // namespace xiaqi::engine
