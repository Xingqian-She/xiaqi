# 连续训练窗口

`make_training_window(game, t, K)` 从[完整复盘](../game_replay/README.md)的第 `t` 个落子前局面展开至多 `K` 手，默认原坐标、策略访问门槛为 1。根观测使用[历史前缀编码](../go_observation/README.md)，胜负按各深度轮到的一方换算。CMake 目标为 `training_window`。[选项、字段与形状](training_window.h) · [窗口实现](training_window.cpp) · [标签与八对称测试](training_window_test.cpp)

[9 至 19 路的奇数棋盘](../go_env/README.md#棋盘尺寸与动作)上，窗口都按 `game.board_size()` 计算。边长为 N 时，观测形状为 `[18,N,N]`，策略目标为 `[K+1,N²+1]`。按边长递增，策略宽度依次为 82、122、170、226、290、362。最后一项是 pass。一个窗口内的观测、动作、策略共用同一张[八对称置换表](../go_env/go_action.h)。

## 四手棋的深度与回传

```cpp
#include "training_window/training_window.h"
#include <iostream>

int main() {
    const auto game = xiaqi::replay_game({
        .game_id = 1, .rules = {xiaqi::kBoard9}, .move_count = 4, .black_result = -1,
        .record_text = "40 40:70 31:30\n41 41:60 22:40\n81 81:90 31:10\n81"});
    const auto window = xiaqi::make_training_window(game, 2, 3);
    std::cout << window.action_length << ' ' << window.policy_target[0][81].item<float>() << '\n';
}
```

输出 `2 0.9`。根之前已实走黑 40、白 41。取 `t=2`、`K=3`，窗口的动作张量是 `[81,81,0]`，`action_length=2`。下表将窗口已有的标签与 Decoder 的输出位置对齐。ROOT 预测第三手落子前的局面，随后每个有效动作位置预测该手走完后轮到的一方。策略标签取该局面走下一手之前的根访问分布。两项掩码依次对应策略和胜负。[张量期望值](training_window_test.cpp)

| 深度 | Decoder 输入 | 当前局面 | 策略目标 | 胜负目标 | 策略 / 胜负掩码 |
| ---: | --- | --- | --- | ---: | --- |
| 0 | `ROOT` | 第三手前，黑 | pass 占 0.9，31 占 0.1 | −1 | 1 / 1 |
| 1 | `a₁=81` | 黑停一手，轮白 | 缺访问次数 | +1 | 0 / 1 |
| 2 | `a₂=81` | 白停一手，终局轮黑 | 无下一手 | −1 | 0 / 1 |
| 3 | 填充 0 | 超出棋谱 | 无 | 0 | 0 / 0 |

认输、双停和达到手数上限时，终局均提供胜负标签。和棋的零值有效。若窗口在终局前截断，最后一列仍可从达标的访问次数获得策略标签，`K=0` 时同理。[截断窗口测试](training_window_test.cpp)

沿同一 `[pass,pass]` 前缀核对一次搜索回传。假设深度 2 叶节点的黑方终局胜负为 `−1`，回到深度 1 的白方父边时本次回报为 `+1`，再回到黑方根边时为 `−1`。每条边的 `Q` 对该边历次**父节点视角**的回报取平均。非终局叶回传模型的胜负预测。[回传实现](../mcts/search_tree.cpp) · [PUCT 与价值回传](../../docs/搜索与训练.md#puct-与价值回传)

同一盘可传入第四个参数 `{.symmetry = xiaqi::BoardSymmetry::Rotate90, .min_policy_visits = 600}`。本例所选窗口只有 100 次访问或缺失访问，策略掩码全为假，胜负按上表监督。根观测的全部历史帧、前 `action_length` 个动作和各深度的策略都使用指定置换。组批后按每行 `action_lengths[b]` 区分有效 A1（动作 0）和右侧填充 0。pass 保持本盘的 N² 编号。[八对称窗口测试](training_window_test.cpp)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L training_window --output-on-failure`。
