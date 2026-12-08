# MuZero 模型

`MuZeroModel::encode` 将根执子方视角的 FP32 观测 `[B,18,9,9]` 编成根记忆 `[B,82,D]`。`decode` 接受同设备的根记忆、动作和有效长度，返回整段隐状态及三头预测。训练入口 `forward` 串起两者，保留动作投影、交叉注意力到 Encoder 的梯度。[公开契约](model.h) · [模型和三头](model.cpp) · [首训配置](<../../MuZero 相关文档/开发规划.md#首训实验配置>)

```cpp
#include "model/model.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>

xiaqi::ModelOutput predict_root(const xiaqi::GoEnv& game, xiaqi::MuZeroModel& model) {
    c10::InferenceMode inference;
    model.eval();
    auto memory = model.encode(xiaqi::root_observation(game).unsqueeze(0).to(model.device()));
    auto ids = torch::TensorOptions().device(model.device()).dtype(torch::kInt64);
    return model.decode(memory, torch::empty({1, 0}, ids), torch::zeros({1}, ids));
}
```

根记忆首位是 CLS，A1 和 J9 分别在索引 1 和 81。Decoder 首位是独立的 ROOT，有效落点取动作 embedding 与投影后的对应根位置之和，pass 只取自己的 embedding。有效长度区分 A1 与右侧填充。整段自注意力含当前位置，各层交叉注意力均读取全部根记忆。深度 `i` 的策略 logits、胜负 `v` 和分差 `d` 对应第 `i` 手之后轮到的一方。预测目数为 `10*d`。[Encoder 与 stem](encoder.cpp) · [动作融合与 Decoder](decoder.cpp) · [RoPE、SDPA 与残差层](attention.cpp)

CPU 代表用例包括逐点 stem 与 RoPE、六项注册参数计数，以及八对称逐元素取址、只含 ROOT 的前向、后缀扰动和三个头的逐位置读出。首训注册参数共 **65,746,944**。按根目录说明构建后用 CTest 标签 `model` 运行。[Encoder 测试](encoder_test.cpp) · [动作与前缀测试](decoder_test.cpp)
