#pragma once

#include "model/model.h"

namespace xiaqi {

/// 同尺寸同设备的位置表。覆盖从 ROOT 到 max_depth（含），仅由规格决定，不持有权重或计算图。
struct PositionTable {
    PositionTable(const ModelConfig& config, int64_t side, int64_t max_depth, torch::Device device);

    RotaryAngles board;  ///< [A,d/2] 二维，CLS 在首位。
    RotaryAngles timed;  ///< [T,A,d/2] 三维，第一维是局部手数。
    int64_t tokens;      ///< 每组潜向量个数 M。

    /// [B,T] 根记忆索引，含 ROOT 及替换为 0 的填充。返回 [B,1,T*M,d/2]。
    RotaryAngles latent_angles(const torch::Tensor& slots) const;
    /// 整窗前 T 组的棋盘查询或各行指定深度的查询，返回 [1,1,T*A,d/2] 或 [B,1,A,d/2]。
    RotaryAngles board_queries(int64_t groups) const;
    RotaryAngles leaf_queries(const torch::Tensor& depths) const;
};

/// 已核对的本段前缀。slots[B,T] 与 depths[B] 为模型设备 int64。ROOT/填充/pass 取 0，落点取 1+a。
struct Prefix {
    torch::Tensor slots;
    torch::Tensor depths;  ///< 每行有效动作数，等于该行末个有效组号。
    int64_t groups() const { return slots.size(1); }
};

/// 动作已确认是合法编号，points=N²。下标 0 留给 CLS，pass 取 0。
constexpr int64_t action_memory_index(int64_t action, int64_t points) {
    return action == points ? 0 : action + 1;
}

/// 核对动作 [B,K]、有效长度 [B] 的形状、设备、类型和有效编号，失败抛 invalid_argument。
/// memory 已通过模型的根记忆校验。只取每行有效手，填充值任意，K 可以为零。
Prefix checked_prefix(const torch::Tensor& memory, const torch::Tensor& actions, const torch::Tensor& lengths);

/// 整窗分组因果掩码 [B,1,T*R,T*M]，R 分别为 M（动力学）或 A（预测读 Z）。
/// 末位查询只需 [B,1,1,T*M]，在本组或本张棋盘上广播。true 表示允许读取。
torch::Tensor group_mask(const Prefix& prefix, int64_t rows_per_group, int64_t tokens);
torch::Tensor leaf_mask(const Prefix& prefix, int64_t tokens);

}  // namespace xiaqi
