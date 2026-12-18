# 9×9 围棋环境

`GoEnv` 拥有一盘棋的规则、执子方、盘面历史及终局结果。默认贴 7 目，最多实走 163 手，两项均可用 `GoRules` 配置。CMake 目标 `go_env` 只使用 C++20 标准库。复盘调用方可将棋谱动作逐手传给 `play`。

| 入口 | 契约 | 实现 | 代表性测试 |
| --- | --- | --- | --- |
| `ActionId`、`action_id`、`parse_gtp_vertex`、`format_gtp_vertex` | [动作与坐标](go_action.h) | [GTP 转换](go_action.cpp) | [82 个动作往返及非法输入](go_action_test.cpp) |
| `BoardSymmetry`、`kBoardSymmetries`、`action_permutation` | [八种棋盘对称](go_action.h) | [原动作到新动作的置换](go_action.cpp) | [逐种核对 B3、全部交叉点与 pass](go_action_test.cpp) |
| `GoEnv`、`play`、`is_legal`、`legal_actions`、`resign`、`result` | [棋规与结果](go_env.h) | [落子、提子、超级劫和面积计分](go_env.cpp) | [从空盘实走的棋规用例](go_env_test.cpp) |
| `board`、`board_history`、`to_play` | [盘面与借用期限](go_env.h) | [历史的提交](go_env.cpp) | [根观测使用方](../go_observation/README.md) |

## 走一盘五手棋

```cpp
#include "go_env/go_env.h"
#include <iostream>

int main() {
    xiaqi::GoEnv env;
    for (auto vertex : {"A2", "A1", "B1", "pass", "pass"}) {
        const auto action = xiaqi::parse_gtp_vertex(vertex);
        if (!action || !env.play(*action)) {
            return 1;
        }
    }
    const auto result = env.result().value();
    std::cout << env.move_count() << ' ' << result.black_result << ' '
              << result.black_margin.value() << '\n';
}
```

第三手黑 B1 提掉白 A1。双方随后停一手，黑方面积为 81，白方获贴 7 目，输出 `5 1 74`。空盘连停时双方棋盘面积均为零，白胜 7 目，棋规测试单独覆盖了这个与 MiniZero 参考实现有差异的局面。`black_result` 固定按黑方视角表示胜负。搜索、训练和认输试算用 `result.outcome_for(player)` 换算为指定一方的胜负。 [MiniZero 计分实现](../../third_party/minizero/minizero/environment/go/go.cpp#L703)

按[根目录构建说明](../../README.md#构建和测试)编译后，运行 `docker compose run --rm -T dev ctest --test-dir build -L go_env --output-on-failure`。
