# MuZero 模型

`MuZeroModel::encode` 将根执子方视角的 FP32 正奇数方盘 `[B,18,N,N]` 编成 `H_0[B,N²+1,D]`。`forward` 串起编码和完整前缀解码。对同一根评估多个前缀时，先调用一次 `prepare_root(H_0)`，再把返回的 `PreparedRoot`、动作和有效长度交给 `decode`。也可以直接传入 `H_0`，两种入口共用解码和读出。[公开契约](model.h) · [前向实现](model.cpp) · [架构与频率](<../../MuZero 相关文档/开发规划.md#模型架构>)

```cpp
#include "model/model.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>

xiaqi::ModelOutput predict_root(const xiaqi::GoEnv& game, xiaqi::MuZeroModel& model) {
    c10::InferenceMode inference;
    model.eval();
    auto memory = model.encode(xiaqi::root_observation(game).unsqueeze(0).to(model.device()));
    auto root = model.prepare_root(memory);
    auto ids = torch::TensorOptions().device(model.device()).dtype(torch::kInt64);
    return model.decode(root, torch::empty({1, 0}, ids), torch::zeros({1}, ids));
}
```

Decoder 以独立的 ROOT 向量开始。有效落点 `a` 读取 `H_0[b,1+a]`，pass 读取 CLS（索引 0），两者共用无 bias 的动作投影。每行的有效长度区分 A1 和右填充。因果自注意力按列、行和实际深度做三维旋转。交叉注意力与策略 Q 均使用该行刚输入的动作坐标，根记忆 K 使用自己的坐标。ROOT、CLS 和 pass 的空间平面固定转 π。[动作与前缀](decoder.cpp) · [RoPE](rotary.cpp) · [SDPA 与残差层](attention.cpp)

根上下文持有根记忆、二维相位和按动作顺序排列的策略 K。K 经逐头 RMSNorm、RoPE，再乘有效初值为 1 的 `softplus(policy.gain_raw)`。返回的 `logits[B,K+1,N²+1]` 是全宽点积除以 `√D`，末项为 pass。胜负 `v` 和分差 `d` 对应每个深度轮到的一方，预测目数为 `10*d`。训练保留至根记忆及增益的计算图。搜索在推理模式下复用同一根和同一份权重的上下文，实走、更新或加载权重后重新准备。[空间策略头](policy.cpp) · [根缓存生命周期](<../../MuZero 相关文档/搜索树与 PUCT.md#同一棵树内的缓存>)

首训注册参数共 **65,925,121**。用 CTest 标签 `model` 可核对以下契约。

| 契约 | 测试 |
| --- | --- |
| stem 展平、特殊相位、六项参数计数 | [Encoder 测试](encoder_test.cpp) |
| 八对称取址与梯度、交叉注意力、完整前缀因果性 | [Decoder 测试](decoder_test.cpp) |
| 64 维和 8 维头的三维频谱、普通点对的平移 | [相位测试](rotary_test.cpp) |
| 9/13/19 路前向、兄弟前缀复用、逐头点积及增益反传、整网平移对照 | [策略与根上下文测试](policy_test.cpp) |

19 路平移对照使用固定种子 23 的未训练小模型，把棋形及两手前缀同时右移一格，在避开三层卷积边界的公共区域对齐落点 logits。CPU FP32 下，ROOT、第一手、第二手的均方根差依次约为 **0.2604、0.0038、0.0025**。关闭 Transformer 残差分支后，两手普通落点前缀的最大绝对差小于 `1e-5`。该组读数用于复核空间相位、特殊 token 与整网行为。[固定输入与对照方法](policy_test.cpp)
