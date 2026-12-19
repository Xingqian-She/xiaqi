# 根观测

`root_observation(const GoEnv&)` 读取围棋环境的执子方和盘面历史，返回独立的连续 CPU `float32` 张量。CMake 目标 `go_observation` 链接 `go_env` 和 LibTorch。 [公开契约](root_observation.h) · [编码实现](root_observation.cpp) · [观测测试](root_observation_test.cpp) · [围棋环境](../go_env/README.md)

| 通道 | `[channel, row, col]` 的含义 |
| --- | --- |
| `2*i`、`2*i+1` | `i=0…7`，当前到七手前的己方、对方棋子。所有帧按当前执子方辨色，缺帧补零，停一手占一帧。 |
| `16`、`17` | 当前执黑、执白各对应一个平面，当值一方全为 1，另一方全为 0。 |

`root_observation(size, history, current)` 接收棋盘尺寸、按时间排列的非空盘面前缀和其末帧的执子方。可选第四个参数 `BoardSymmetry` 指定所有历史平面的坐标，默认取恒等变换。两个入口共用同一份编码，按本盘边长 N 返回 `[18,N,N]`。若所读历史帧的长度与 N² 不符则抛出 `std::invalid_argument`。训练窗口用同一置换对齐观测、实走动作和策略。[动作置换](../go_env/go_action.h) · [八种变换与实走对照](../training_window/training_window_test.cpp)

`observation_board_size(obs)` 为[单盘模型评估和 Encoder 缓存](../selfplay/README.md)读取单个根观测的 `BoardSize`。输入须为 CPU `float32 [18,N,N]`，N 须属于 `kBoardSides`，否则抛出 `std::invalid_argument`。

## 读取落子后的模型输入

```cpp
#include "go_env/go_env.h"
#include "go_observation/root_observation.h"
#include <iostream>

int main() {
    xiaqi::GoEnv env({xiaqi::kBoard9});
    if (!env.play(40)) {  // 黑 E5
        return 1;
    }
    auto observation = xiaqi::root_observation(env);  // [18, 9, 9]，轮白
    std::cout << observation[1][4][4].item<float>() << '\n';  // 对方黑子，输出 1
}
```

每次调用都会分配张量。调用方可以保存它、修改它，或用 `observation.unsqueeze(0)` 增加批次维度。按[根目录构建说明](../../README.md#构建和测试)编译后，运行 `docker compose run --rm -T dev ctest --test-dir build -L go_observation --output-on-failure`。
