#pragma once

#include "engine/game_json.h"
#include "model/model.h"

namespace xiaqi::engine {

/// 按每盘自身尺寸复用棋谱与窗口规则，按实走顺序返回每个落子前局面的 {ply,v,target}，均按当时执子方。
/// 同步借用模型并切到 eval，按正 batch_size 分块，不写经验池。零手返回空数组。
/// 非正批量抛 invalid_argument，非法棋谱沿用 replay_game 的异常。
Json value_probe(PolicyValueModel& model, const GameRecord& record, int64_t batch_size);

}  // namespace xiaqi::engine
