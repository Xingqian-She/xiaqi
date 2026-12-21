# 根记忆与前缀解码模型

`PolicyValueModel::encode` 将根执子方视角的 FP32 正奇数方盘 `[B,18,N,N]` 编成 `H_0[B,N²+1,D]`。`forward` 串起编码和完整前缀解码。对同一根评估多个前缀时，先调用一次 `prepare_root(H_0)`，再把返回的 `PreparedRoot`、动作和有效长度交给 `decode`。也可以直接传入 `H_0`，两种入口共用解码和读出。[公开契约](model.h) · [前向实现](model.cpp) · [Encoder](encoder.cpp) · [模型架构与设计直觉](../../docs/模型架构.md)

[has_tengen](rotary.h) 检查正奇数边长，编码、准备根记忆、分支推理和相位表都用它保证天元位于交叉点。模型张量接口只要求正奇数方盘，对局尺寸由 [BoardSize](../go_env/README.md#棋盘尺寸与动作) 限定在 9 至 19 路。天元的空间相位为零，CLS、ROOT 和 pass 的空间相位固定为 π。[原点与相位差](../../docs/模型架构.md#位置编码与分支缓存)

```cpp
#include "model/model.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>

xiaqi::ModelOutput predict_root(const xiaqi::GoEnv& game, xiaqi::PolicyValueModel& model) {
    c10::InferenceMode inference;
    model.eval();
    auto memory = model.encode(xiaqi::root_observation(game).unsqueeze(0).to(model.device()));
    auto root = model.prepare_root(memory);
    auto ids = torch::TensorOptions().device(model.device()).dtype(torch::kInt64);
    return model.decode(root, torch::empty({1, 0}, ids), torch::zeros({1}, ids));
}
```

Decoder 以独立的 ROOT 向量开始。有效落点 `a` 读取 `H_0[b,1+a]`，pass 读取 CLS（索引 0），两者共用无 bias 的动作投影。每行的有效长度区分 A1 和右填充。因果自注意力按列、行和实际深度做三维旋转。交叉注意力与策略头各自投影 Q 和 K。查询使用该行当前输入的位置，键使用各自根 token 的位置。ROOT、CLS 和 pass 的空间平面固定转 π。[动作与前缀](decoder.cpp) · [RoPE](rotary.cpp) · [SDPA 与残差层](attention.cpp)

根上下文持有根记忆、二维相位和按动作顺序排列的策略 K。K 经逐头 RMSNorm、RoPE，再乘有效初值为 1 的 `softplus(policy.gain_raw)`。动作张量有 `U` 列时，返回的 `logits[B,U+1,N²+1]` 是全宽点积除以 `√D`，末项为 pass。`v[B,U+1]` 是每个位置执子方的胜负价值。两项输出均包含第 0 列 ROOT。无效填充列由训练掩码排除。[公开输出](model.h) · [价值头](model.cpp)

训练保留至根记忆及增益的计算图。搜索在推理模式下复用同一根和同一份权重的上下文，实走、更新或加载权重后重新准备。[空间策略头](policy.cpp) · [换根与缓存生命周期](../../docs/搜索与训练.md#实走后换根)

首训注册参数共 **282,770,689**。用 CTest 标签 `model` 可核对以下契约。

| 契约 | 测试 |
| --- | --- |
| stem 展平、六种棋盘的天元与固定偏移、特殊相位、六项参数计数 | [Encoder 测试](encoder_test.cpp) |
| 八对称取址与梯度、交叉注意力、完整前缀因果性、增量隐状态与价值读出 | [Decoder 测试](decoder_test.cpp) |
| 64 维和 8 维头的三维频谱、普通点对的平移 | [相位测试](rotary_test.cpp) |
| 六种奇数棋盘的同权重前向、兄弟前缀复用、逐头点积及增益反传、整网平移对照 | [策略与根上下文测试](policy_test.cpp) |

[19 路平移对照](policy_test.cpp) 把棋形及两手前缀同时右移一格，在避开卷积边界的公共区域对齐落点 logits。关闭 Transformer 残差分支后，两手普通落点前缀的最大绝对差应小于 `1e-5`。

## 分支推理与槽位

`SearchInference` 在一次 `selfplay` 中绑定同一模型和棋盘边长 N。真实根通过 `encode(observations)` 和 `prepare_encoded(slots, memory)` 合批编码与准备，每盘返回带任务、槽号和代次的句柄。叶批传入各行自己的动作、从 ROOT 到父节点的编号，以及待扩展节点的编号。`evaluate_segment` 按输入行序返回末位 FP32 策略 logits `[B,1,N²+1]` 和胜负价值 `[B,1]`，序列维均保留为 1。关闭 `use_kv_cache` 时通过同一个接口运行完整前缀作为参照。[公开契约](search_inference.h) · [槽位实现](search_inference.cpp) · [合批调用方](../selfplay/README.md#跨盘合批) · [物理批量统计](../engine/协议.md#合批统计)

| 预分配区 | 物理布局 | 9 路、32/4 模型 32 盘、预算上限 600 |
| --- | --- | --- |
| 分支自注意力 K/V | `[盘数 × (1+最大预算), 层, 2, 头, 头维]` | 450.75 MiB。每盘第 0 格为 ROOT，每次新扩展最多占一格 |
| 根交叉注意力 K/V | `[盘数, 层, 2, 头, 1+N², 头维]` | 61.5 MiB。每层根 K 已完成二维旋转 |

分段路径用 `prepare_encoded` 建真实根，`evaluate_segment` 按已解码节点记录的父编号和进入动作核对整段前缀，避免读取同段另一分支的 KV。调用方保证每行的编码来自这一段，推理器不重走棋规。真实根的交叉 KV 按盘持有，其他段按批准备，自注意力 KV 按树内编号写入。棋规终局无需写入 KV。每批叶按整批祖先编号一次 Gather 全部层，当前 token 按段内深度计算三维旋转，完成后将新节点 K/V 合批写回。段长 5 时最长可见路径为 ROOT 加 4 手，第 5 手读新段 ROOT。

一次根搜索跨所有分支至多扩展与预算等量的子节点，首训慢搜预算为 600。实走或同槽新局使旧根句柄失效，其他棋局可继续推理。采集请求结束即析构根记忆和两块 KV 池，再训练时 CUDA 分配器可复用显存。初始化 32/4 的 CUDA 测试核对两次换段、深度 11 与另一段兄弟分支的完整前缀输出。[增量 Decoder](decoder.cpp) · [逐层 SDPA](attention.cpp) · [跨段测试](search_inference_test.cpp)

单 token 自注意力使用 `is_causal=false` 和布尔掩码 `[B,1,1,T]`，仅 `j <= depth[b]` 的键为 true。CPU 小模型在六种尺寸上对齐缓存推理和完整前缀，逐项检查 ROOT、右上角、动作 81、pass、不同长度的兄弟分支和两次换段。9 路另有 CUDA 对照。对长度 2 和 6 的两行，以零 QK 点积、奇数 V 得到均值 2 和 6。放大短行的补齐 K/V 后两值不变，改变短行最后一个可见 V 后得到 4 和 6。另有测试加载步数相同的两份不同权重，逐项核对新根和新分支。[缓存与掩码测试](search_inference_test.cpp) · [换权重测试](../selfplay/selfplay_test.cpp)
