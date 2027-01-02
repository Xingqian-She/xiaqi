#pragma once

#include "checkpoint/checkpoint.h"
#include "engine/game_json.h"
#include "selfplay/selfplay.h"
#include "training/step.h"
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

}  // namespace xiaqi::engine
