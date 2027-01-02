#pragma once

#include "engine/settings.h"

namespace xiaqi::engine {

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
