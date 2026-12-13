# 连续训练窗口

`make_training_window(game, t, K)` 从[完整复盘](../game_replay/README.md)的第 `t` 个落子前局面展开至多 `K` 手，默认原坐标、策略访问门槛为 1。根观测使用[历史前缀编码](../go_observation/README.md)，各深度的胜负和分差按当时执子方换算。CMake 目标为 `training_window`。[选项、字段与形状](training_window.h) · [窗口实现](training_window.cpp) · [标签与八对称测试](training_window_test.cpp)

## 四手棋的深度与回传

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

输出 `2 0.9`。根之前已实走黑 40、白 41。取 `t=2`、`K=3`，窗口的动作张量是 `[81,81,0]`，`action_length=2`。下表将窗口已有的标签与 Decoder 的输出位置对齐。ROOT 预测第三手落子前的局面，随后每个有效动作位置预测该手走完后轮到的一方。策略标签取该局面走下一手之前的根访问分布。三项掩码依次对应策略、胜负、分差。[测试中的张量期望值](training_window_test.cpp#L11)

| 深度 `i` | Decoder 输出位置 | `t+i` 局面与执子方 | 策略目标 | 胜负目标 | 原始分差（目） | 三项掩码 |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 0 | `ROOT` | 第三手前，黑 | 81 占 0.9，31 占 0.1 | −1 | −7 | 1 / 1 / 1 |
| 1 | `a₁=81`，黑 pass | 第四手前，白 | 缺访问次数，全零 | +1 | +7 | 0 / 1 / 1 |
| 2 | `a₂=81`，白 pass | 真实终局，轮黑 | 终局，全零 | −1 | −7 | 0 / 1 / 1 |
| 3 | 右侧填充 0 | 超出棋谱 | 全零 | 0 | 0 | 0 / 0 / 0 |

本例双方各占一个交叉点，白方获贴 7 目。`score_target` 保存原始 `float64` 净目数，`score_offset` 在计分列保存本方有符号贴目（黑 −7、白 +7），其他列填零。两者相减为整数面积差，八对称不改变它。面积计分和棋的零分差有效，认输局整盘屏蔽分差。若窗口最后一个有效输出仍在终局之前，且该局面根访问数达标，它仍有策略标签。`K=0` 时也按这一规则监督 ROOT。[截断窗口测试](training_window_test.cpp#L57) · [分差缩放与训练损失](../../docs/搜索与训练.md#从棋谱到训练标签)

沿同一 `[pass,pass]` 前缀核对一次搜索回传。假设深度 2 叶节点的黑方预测 `v=−1`，回到深度 1 的白方父边时本次回报为 `+1`，再回到黑方根边时为 `−1`。每条边的 `Q` 对该边历次**父节点视角**的回报取平均。表中的终局和标签来自实走复盘，合法搜索在规则终局回传同一精确胜负，非终局叶回传模型胜负预测。[回传实现](../mcts/search_tree.cpp#L133) · [PUCT 与价值回传](../../docs/搜索与训练.md#puct-与价值回传)

同一盘可传入第四个参数 `{.symmetry = xiaqi::BoardSymmetry::Rotate90, .min_policy_visits = 600}`。本例所选窗口只有 100 次访问或缺失访问，策略掩码全为假，胜负与分差按上表监督。根观测的全部历史帧、前 `action_length` 个动作和各深度的策略都使用指定置换。组批后按每行 `action_lengths[b]` 区分有效 A1（动作 0）和右侧填充 0，pass 始终为 81。[动作坐标契约](../go_env/go_action.h) · [八对称窗口测试](training_window_test.cpp#L123)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L training_window --output-on-failure`。
