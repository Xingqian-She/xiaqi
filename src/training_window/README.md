# 连续训练窗口

`make_training_window(game, t, K)` 从[完整复盘](../game_replay/README.md)的第 `t` 个落子前局面展开至多 `K` 手。根观测使用[历史前缀编码](../go_observation/README.md)，各深度的价值按当时执子方换算。CMake 目标为 `training_window`。[字段、形状和所有权](training_window.h) · [窗口实现](training_window.cpp) · [四手棋和逐帧对照测试](training_window_test.cpp)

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

长度为 `K` 的动作张量在有效动作之后填零。深度 `0…K` 的监督由策略和价值各自的掩码控制。一盘有 `T` 个窗口起点，终局可以出现在窗口内。最后一手的策略缺失时仍能取得终局价值。

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L training_window --output-on-failure`。
