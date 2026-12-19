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
    ReplayBufferConfig pool{};
    torch::Device device = torch::kCPU;
    int64_t seed = 0;
    int64_t selfplay_seed = 0;  ///< 只控制新盘的随机流，独立于模型初始化与训练采样。
};

/// 校验 engine/model/optimizer/training/pool 及 selfplay，拒绝未知字段。策略门槛由采棋预算推导。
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
/// 输入为已提交的行；结构错误带整型 ID 时逐盘拒绝。缺少整型 ID 时整条请求失败。
/// 复盘、整盘淘汰与 ID 去重由借用的池负责；返回各列表及最终留存状态。
Json import_games(ReplayBuffer& pool, const Json& games);

}  // namespace xiaqi::engine
