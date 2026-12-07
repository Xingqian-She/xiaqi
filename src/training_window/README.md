# 连续训练窗口

`make_training_window(game, t, K)` 从[完整复盘](../game_replay/README.md)的第 `t` 个落子前局面展开至多 `K` 手，默认原坐标、策略访问门槛为 1。根观测使用[历史前缀编码](../go_observation/README.md)，各深度的胜负和分差按当时执子方换算。CMake 目标为 `training_window`。[选项、字段与形状](training_window.h) · [窗口实现](training_window.cpp) · [标签与八对称测试](training_window_test.cpp)

```cpp
#include "training_window/training_window.h"
#include <iostream>

int main() {
    const auto game = xiaqi::replay_game({
        .game_id = 1, .move_count = 4, .black_result = -1,
        .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"});
    const auto window = xiaqi::make_training_window(game, 2, 3);
    std::cout << window.action_length << ' ' << window.policy_target[0][81].item<float>() << '\n';
}
```

输出 `2 0.9`。根局面轮黑，两次真实 `pass` 后到达终局。这个窗口的全部标签如下。

| 输出 | 第三手前，黑 | 第四手前，白 | 终局，黑 | 填充 |
| --- | ---: | ---: | ---: | ---: |
| 策略掩码 | 1 | 0 | 0 | 0 |
| 价值掩码 | 1 | 1 | 1 | 0 |
| 价值目标 | −1 | +1 | −1 | 0 |
| 分差掩码 | 1 | 1 | 1 | 0 |
| 分差目标（目） | −7 | +7 | −7 | 0 |

本例双方各占一个交叉点，白方获贴 7 目。`score_target` 保存原始 `float64` 目数。面积计分和棋的 `score_mask` 在所有真实位置为真，认输局整盘为假。终局屏蔽策略，填充位置屏蔽全部目标。 [分差缩放与训练损失](<../../MuZero 相关文档/开发规划.md#训练展开>)

同一盘可传入第四个参数 `{.symmetry = xiaqi::BoardSymmetry::Rotate90, .min_policy_visits = 400}`。本例所选窗口只有 100 次访问或缺失访问，策略掩码全为假，价值与分差按上表监督。根观测的全部历史帧、前 `action_length` 个动作和各深度的策略都使用指定置换。落点 0 是 A1，停一手是 81，动作有效长度之后填零。 [动作坐标契约](../go_env/go_action.h)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L training_window --output-on-failure`。
