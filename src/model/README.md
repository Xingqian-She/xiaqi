# 潜空间模型

[`PolicyValueModel`](model.h) 表征段起点，沿给定的动作序列推演，再从每个局面的新棋盘表示读出策略和胜负。输入动作由棋谱或 MCTS 提供。棋规、合法边归一化和终局判断归[搜索流程](../../docs/搜索与训练.md)负责。各尺寸使用同一套权重。[数学定义](../../docs/模型架构.md) · [正式配置](../../xiaqi/configs/first_train.toml)

## 一次前向

```cpp
#include "model/model.h"
#include "go_observation/root_observation.h"
#include <c10/core/InferenceMode.h>

void predict(xiaqi::PolicyValueModel& model, const xiaqi::GoEnv& env) {
    c10::InferenceMode guard;
    model.eval();
    auto obs = xiaqi::root_observation(env).unsqueeze(0).to(model.device());
    auto h = model.encode(obs);
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(model.device());
    auto actions = torch::full({1,1},env.board_size().pass(),options);
    auto lengths = torch::ones({1},options);
    auto both = model.decode(h,actions,lengths);       // ROOT 和 pass 后的局面
    auto last = model.predict_leaf(h,actions,lengths); // 只读 pass 后的局面
}
```

示例假定 pass 后未终局。实际搜索在调用模型前先重放棋规。训练使用 `model.forward(obs,actions,lengths)`，等价于 `decode(encode(obs),actions,lengths)`。不要在训练前向启用 `InferenceMode`。H₀ 的直接读出和经 Z 的两条梯度路径都要保留。

设 A=N²+1，K 为动作列数，T=K+1，M 为每组向量数，D 为模型宽度。张量都在模型设备上。B 行可有不同的有效动作数，右侧填充不会被有效位置读到。K=0 时仍有 ROOT。

| 入口 | 输入与结果 | 独立核对 |
| --- | --- | --- |
| [表征](encoder.cpp) | FP32 观测 `[B,18,N,N]` → H₀ `[B,A,D]`。CLS 在 0，动作 a 取 1+a，pass 取 CLS | [双卷积残差、展平、参数量](encoder_test.cpp) |
| [前缀](prefix.h) · [相位](rotary.h) | int64 动作 `[B,K]` 和有效手数 `[B]` → 记忆下标、段内手数及整组可见掩码 | [天元、特殊相位、频谱](rotary_test.cpp) |
| [动力学](dynamics.cpp) | ROOT 或动作投影加 M 个身份向量。自注意力读本组和祖先组，交叉注意力读 H₀，得到 Z `[B,T,M,D]` | [取址、八对称、分组均值和增量](dynamics_test.cpp) |
| [预测和双头](prediction.cpp) | 每手从 H₀ 读本段 Z，再在同手全盘交换信息。输出 `logits[B,T,A]` 和执子方 `v[B,T]`，末位动作为 pass。叶推理的 T 为 1 | [六尺寸、截断、双头、H₀ 梯度](policy_test.cpp) |

[层实现](attention.h)共享 Q/K 逐头归一化、旋转、SDPA、SwiGLU 和逐通道残差缩放。网络自行安排子层顺序。正式模型共 77,863,168 个可训练参数。配置的十一项规格都写入[检查点](../checkpoint/README.md#文件格式与发布)。

## 分支推理与槽位

[`SearchInference`](search_inference.h) 由一次采集或探测任务独占。调用者固定模型、权重、设备和尺寸，按行传入与本段匹配的 H₀。真实根用 `prepare_encoded` 创建句柄。叶用 `evaluate_segment` 提交动作后缀、从段根到父节点的整树编号以及本叶编号。新段的后缀和祖先列表为空，仍沿用整树的节点号。提交前核对任务、槽、代次和整条父链。越界、未写入、重复、跨段或动作不符均报错。

- `FullPrefix`（`full_prefix`）每次投影 H₀ 并重算整段动力学，每行只更新末个有效局面的一张棋盘。
- `RootProjection`（`root_projection`）只保留真实根的读根投影，每批重算有效前缀。无需分支池。
- `Branch`（`branch_a`）对应方案 A。真实根投影按槽保留，其他段按批重新投影。每个新节点只追加当前组，临时按行收集同段祖先。预测每层对可见 Z 投影，读出后即释放临时棋盘。

合批后，主机先核验全部句柄、祖先和动作，再把当前批用到的坐标、深度、槽号和读写位置一次送到设备。普通前向遇到连续的盘槽时直接取视图，离散槽按输入顺序收集。未写的终局编号不得作为祖先，临时填充使用本段已写好的 ROOT。[复用、错槽与重放测试](search_inference_test.cpp)

### 用 CUDA Graph 重放网络前向

`InferenceOptions::cuda_graphs` 只用于 `RootProjection` 和 `Branch`。每个任务在独立流热身，按批量上限录制 [CUDA Graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)。同一张图的张量地址和形状固定，每次只更新输入。录制和普通解码共用 `run_network`。工作区和图都随任务释放，训练后重新建立。CPU、没有根投影、段长为 1 或显存余量不足时继续用普通前向。

- **真实根后缀。** 按 1、4、8、16、24、32、48、64 行递增，最后一档截到任务槽数。选不小于真实行数的最小一档，段内最多五组，包含 ROOT。补齐行独立计算，只读本批首个有效盘槽的根。有效列受真实长度和原有掩码约束。
- **棋盘编码、真实根和段根、换段后的非空后缀。** 录制 1 至 4 行的实际形状，避免改变卷积看到的批量。编码保存独立的 H₀。对真实根和换段后的请求，图内先为当前记忆做投影，只有真实根更新固定池。
- 超过对应行数或组数上限时走普通前向。任务只在准备时录制一次，短请求要把录制也计入成本。

分支模式在图内读取本段祖先，返回新增 K/V 与 Z。回放完只提交真实行，避免填充覆盖别的棋局。策略和价值只复制真实行，调用者持有的结果不被下次重放覆盖。选边、落子和随机抽样都在图外。测试特意让槽 0 在补齐期间闲置，再逐元素核对其内容。

### 固定池与工作区

令 S 为盘槽数，C 为每槽节点数（最大预算加一），G 为动力学层数，H 为头数，d 为头宽。下表取正式配置 9 路、32 盘、预算 600，均为 FP32 净字节。图的输入、输出和工作区另计，比较真实占用时读设备峰值。

| 固定池 | 形状 | 占用 |
| --- | --- | ---: |
| 动力学自注意力 K/V | `[S*C,G,2,H,M,d]` | 1,803 MiB |
| 最终 Z | `[S*C,M,D]` | 150.25 MiB |
| 真实根交叉注意力 K/V | `[S,G,2,H,A,d]` | 61.5 MiB |

[预检](cache_budget.cpp)先保护前向预留与 2 GiB 运行余量，固定池不足时报告回退。随后[逐盘 H₀ 缓存](../selfplay/README.md#encoder-缓存与认输)按实际剩余容量确定额度。实走用 `release` 使旧根失效，换任务后旧句柄也失效。测试可用 `snapshot` 获取已写入组的 CPU 副本。训练和存档都不持有推理缓存。

日常 CTest 标签 `model`、`inference` 分别核对网络与[分支推理](search_inference_test.cpp)。[满载用例](../selfplay/latent_load_test.cpp)单独运行，命令见[自博弈加速验收](../../docs/自博弈加速验收.md)。
