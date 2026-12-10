# 单手搜索与实走

`search_and_play` 在真实局面取得一次合法动作和一次根观测，驱动一棵 [SearchTree](../mcts/README.md) 搜满本手预算，随后执行 `GoEnv::play`。返回值持有落子前的根执子方、根模型价值、分配的预算以及可直接写入棋谱的 `RecordedMove`。每手重新建立评估上下文。 [公开契约](search_move.h) · [单手实现](search_move.cpp) · [实走与复盘测试](search_move_test.cpp)

## 两次停一手

```cpp
#include "search_move/search_move.h"
#include <iostream>

int main() {
    using namespace xiaqi;
    GoEnv env;
    const RootEvaluator evaluate = [](const torch::Tensor&) {
        SearchPrediction pass;
        pass.priors[kPass] = 1;
        return RootEvaluation{pass, [pass](std::span<const ActionId>) { return pass; }};
    };
    std::vector<RecordedMove> moves;
    while (auto result = search_and_play(env, evaluate, {.budget = 1, .max_depth = 1})) {
        moves.push_back(result->move);
    }
    std::cout << serialize_record_text(moves) << '\n';
}
```

输出为下列两行。传给 `replay_game` 并使用默认贴目时，双停终局的黑方分差为 −7 目。

```text
81 81:1
81 81:1
```

上例使用固定预测器。GTP、评测或确定性测试可各自传入 `SearchLimits`，取访问数最大的合法边，并列取较小动作编号。[双停、换根与回调生命周期测试](search_move_test.cpp#L21) · [棋谱编解码](../game_record/README.md)

## 接入真实模型

`RootEvaluator` 每个真实根调用一次，输入是独立的 CPU `float32 [18,9,9]` 张量，该引用只借给本次调用。第 6 步的适配器在推理模式下准备一次本手根上下文，叶回调按值持有它。[接口与借用期限](search_move.h#L15) · [模型与根上下文](../model/README.md)

```text
根回调(观测)
    root = model.prepare_root(model.encode(加批次维并送到模型设备的观测))
    定义 评估(动作前缀)，按值捕获 root
        actions, lengths = 在模型设备上生成 int64 [1,K] 的前缀和 [1] 的有效手数
        输出 = model.decode(root, actions, lengths)
        priors = softmax(输出.logits 的末位, 动作轴)
        value = 输出.v 的末位（已含 tanh）
        返回 SearchPrediction{priors, value}
    返回 RootEvaluation{评估(空前缀), 评估}
```

树请求的是从本根出发的非空动作前缀，只含动作 ID。适配器返回的 82 个先验按 ID 排列，价值取末位执子方视角。实走或异常退出后释放本手回调，下一手重新编码。单盘可直接传入 `model_root_evaluator(model)`，多盘由 `SelfPlay` 合批建根并复用模型上下文。[模型适配器](../selfplay/README.md) · [调用次数测试](search_move_test.cpp) · [单盘与合批实走对照](../selfplay/selfplay_test.cpp)

## 自对弈预算与温度

自对弈入口另接收调用方持有的随机数引擎。下面复用双停示例的 `evaluate`，从空盘实走一手。`max_depth` 来自独立的搜索配置，这里取 2。训练窗口允许 `K=0`，搜索深度须为正整数。[搜索限制](../mcts/search_tree.h#L21) · [根窗口测试](../training_window/training_window_test.cpp#L57)

```cpp
GoEnv selfplay;
constexpr int max_search_depth = 2;
std::mt19937_64 rng(42);
SelfPlaySearchOptions options{.max_depth = max_search_depth, .budget_mode = SearchBudgetMode::Mixed};
auto result = search_and_play(selfplay, evaluate, options, rng);
```

固定模式默认每手 400 次，可用 `fixed_budget` 指定正预算。混合模式在每个真实根独立抽一次，`fast_budget=100`、`slow_budget=400`、`slow_probability=0.2`。引擎与单盘入口共用 `draw_search_limits` 和 `finish_search_move`。每手 `result->move.visits` 的次数之和等于实际预算。成功实走时才提交本手的随机数状态。

默认温度为 1，自对弈按原始访问次数采样。温度为 2 时，次数 1、4 对应权重比 1∶2。温度为零时取最大访问数，并列取较小动作编号。棋谱在三种情况下都保留次数 1、4。混合模式的训练窗口传入 `min_policy_visits = kSlowSearchBudget`，固定模式使用门槛 1。 [预算、温度与训练掩码测试](selfplay_search_test.cpp) · [训练窗口](../training_window/README.md)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L search_move --output-on-failure`。
