#pragma once

#include "engine/protocol.h"

namespace validation {
using namespace xiaqi;
using engine::Json;

/// 仅在验证区使用。预算 0 表示直接取根先验，不建树；其余两项遵守 SearchLimits 和换段契约。
struct Method {
    int budget = 0, depth = 0, segment = 0;
    bool sample = false;  ///< 只为主赛保留各深度首个非终局新叶，不增加搜索预算。
};

/// 传入当前非终局与相同宽度的预测，复制升序合法动作、合法概率和根首选。无合法质量时均分。
Json direct(const GoEnv& env, const SearchPrediction& prediction);

/// 同一选手在一批独立的非终局上各想一手，返回同序统计，不改变局面。
/// 串行借用已加载的模型和完整历史，使用 FP32，所有根值和 Q 均为当前执子方视角。
/// sample 时另存各深度首个新叶的动作前缀和该叶执子方预测，不参与选边。
/// 空批、非法预算或非法预测抛异常。用于小批和对照时也可只传一行。
Json decide(PolicyValueModel& model, const std::vector<GoEnv>& roots, Method method);

/// 按原顺序在新盘实走。非法着或在终局后继续则报错。
GoEnv replay(GoRules rules, const std::vector<int>& actions);

/// 读取完整终局，返回黑方结果、黑方净目与原因。非终局抛异常。
Json ending(const GoEnv& env);

/// 对同一条真实轨迹的共同落子前位置 j，计算列 d=0..5 的全动作 log p 和目标执子方 v。
/// old 只取慢搜手的 ROOT。历史盘用 replay_game 与训练窗口复核；实战盘不生成伪标签。
/// 借用的模型依次对应返回值中的权重维，行内的预测按深度递增。非法棋谱或标签不符时报错。
Json diagnose(const engine::Settings& settings, const Json& request, std::vector<PolicyValueModel*> models);
}  // namespace validation
