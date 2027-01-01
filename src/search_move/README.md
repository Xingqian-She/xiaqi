# 单手搜索与实走

`search_and_play` 在真实局面取得一次合法动作和一次根观测，驱动一棵 [SearchTree](../mcts/README.md) 搜满本手预算，随后执行 `GoEnv::play`。返回值持有落子前的根执子方、根模型价值、分配的预算以及可直接写入棋谱的 `RecordedMove`。每手重新建立评估上下文。 [公开契约](search_move.h) · [单手实现](search_move.cpp) · [实走与复盘测试](search_move_test.cpp)

搜索从 [GoEnv](../go_env/README.md) 取得棋盘尺寸。整手的合法落点、pass、预测和根噪声共用这一套动作编号。评估器返回的先验宽度错误，或提交实走时树与环境的尺寸不同，都会在实走前抛出 `std::invalid_argument`。

`LeafReplay` 为每盘保留一份试走空间。每次都从真实根复制完整状态，包括棋规、曾经占过的点和位置超级劫历史。向已有副本赋值可以复用历史各帧的内存。遇到终局或非法前缀后，下一次照常从真实根开始。前次返回的合法动作和分段观测由调用方持有。

## 两次停一手

```cpp
#include "search_move/search_move.h"
#include <iostream>

int main() {
    using namespace xiaqi;
    GoEnv env({kBoard9});
    const RootEvaluator evaluate = [size = env.board_size()](const torch::Tensor&) {
        SearchPrediction pass{size};
        pass.priors[size.pass()] = 1;
        return RootEvaluation{pass, [pass](std::span<const ActionId>) { return pass; }};
    };
    std::vector<RecordedMove> moves;
    while (auto result = search_and_play(env, evaluate, {.budget = 1, .max_depth = 1})) {
        moves.push_back(result->move);
    }
    std::cout << serialize_record_text(env.board_size(), moves) << '\n';
}
```

输出为下列两行。传给 `replay_game` 并使用默认贴目时，双停终局的黑方分差为 −7 目。

```text
81 81:1
81 81:1
```

上例使用固定预测器。确定性调用者传入 `SearchLimits`，取访问数最大的合法边，并列取较小动作编号。[双停、换根与回调生命周期测试](search_move_test.cpp) · [棋谱编解码](../game_record/README.md)

## 接入真实模型

`RootEvaluator` 每个真实根及首次建立的分段起点各调用一次，输入是独立的 CPU `float32 [18,N,N]` 张量，该引用只借给本次调用。自对弈模块的 `model_root_evaluator` 在推理模式下编码一次该段起点，叶回调按值持有 H₀。[接口与借用期限](search_move.h) · [模型与根上下文](../model/README.md)

```text
根回调(观测)
    size = observation_board_size(观测)
    root = model.encode(加批次维并送到模型设备的观测)
    定义 评估(动作前缀)，按值捕获 root
        actions, lengths = 在模型设备上生成 int64 [1,K] 的前缀和 [1] 的有效手数
        输出 = model.predict_leaf(root, actions, lengths)
        priors = softmax(输出.logits 的末位, 动作轴)
        value = 输出.v 的末位（已含 tanh）
        创建 SearchPrediction{size, value}，将 priors 按编号写入后返回
    返回 RootEvaluation{评估(空前缀), 评估}
```

## 手算深层回传

从空盘黑先、贴 7 目开始。根的 A1、J9 各占先验一半，之后把先验全部给表中下一手，非终局估值均为零。下表的访问数按 (A1, J9) 排列。同一行只变整树上限，噪声和认输关闭，温度为零。[手算、长历史超级劫与换根测试](search_move_test.cpp)

| 根回传 | A1 路线 | J9 路线 | 有限深度 | 默认不限深度 |
| --- | --- | --- | --- | --- |
| 13 | `A1 B1 pass A2 pass pass` | `J9 pass H9 pass G9 pass pass` | 深度 5 得 (7,6) | (6,7) |
| 25 | `A1 J9 B1 H9 C1 G9 D1 F9 E1 E9 pass pass` | `J9 pass H9 pass G9 pass F9 pass E9 pass D9 pass pass` | 深度 10 得 (13,12) | (12,13) |

第一组分别白胜和黑胜。第二组两条路线各在深度 5、10 建立新段，深度 12 和 13 双停，分别白胜和黑胜。终局走棋规回传，不调用模型。确定性入口 `search_and_play(env, evaluate, {.budget=25})` 只在真实根实走一次。

树返回从真实根出发的动作，评估回调接收从所属分段起点出发的后缀。适配器返回的 N²+1 个先验按 ID 排列，价值取末位执子方视角。实走或异常退出后释放本手回调，下一手重新编码。单盘可直接传入 `model_root_evaluator(model)`，多盘由 `SelfPlay` 合批建根并复用模型上下文。[模型适配器](../selfplay/README.md) · [调用次数测试](search_move_test.cpp) · [单盘与合批实走对照](../selfplay/selfplay_test.cpp)

## 自对弈预算与温度

自对弈入口另接收调用方持有的随机数引擎。下面复用双停示例的 `evaluate`，从空盘实走一手。这里显式限制深度为 2。默认 `max_depth=0` 无硬上限，`segment_length=5` 周期性重编码。训练窗口允许 `K=0`。[搜索限制](../mcts/search_tree.h) · [根窗口测试](../training_window/training_window_test.cpp)

```cpp
GoEnv selfplay({kBoard9});
constexpr int max_search_depth = 2;
std::mt19937_64 rng(42);
SelfPlaySearchOptions options{.max_depth = max_search_depth, .budget_mode = SearchBudgetMode::Mixed};
auto result = search_and_play(selfplay, evaluate, options, rng);
```

固定模式默认每手 600 次，可用 `fixed_budget` 指定正预算。混合模式在每个真实根独立抽一次，`fast_budget=100`、`slow_budget=600`、`slow_probability=0.25`。引擎与单盘入口共用 `draw_search_limits` 和 `finish_search_move`。每手 `result->move.visits` 的次数之和等于实际预算。成功实走时才提交本手的随机数状态。

`move_temperature(size, t)` 按边长 N 和已实走手数 t 计算温度。未设置 `temperature_end` 时保持初温，正式模板从 1 向 0.5 衰减，半衰期为 2N 手，9 路是 18 手。温度为 2 时，次数 1、4 对应权重比 1∶2。温度为零时取最大访问数，并列取较小动作编号。棋谱在三种情况下都保留次数 1、4。混合模式的策略门槛取配置的 `slow_budget`（默认 600），固定模式使用门槛 1。 [预算、温度与训练掩码测试](selfplay_search_test.cpp) · [训练窗口](../training_window/README.md)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L search_move --output-on-failure`。
