# 围棋环境

`GoEnv` 拥有一盘棋的规则、执子方、盘面历史及终局结果。不同尺寸的棋局可以在同一进程交错实走。CMake 目标 `go_env` 只使用 C++20 标准库。

## 棋盘尺寸与动作

构造 `GoRules` 时传入 `BoardSize`。[kBoardSides](go_action.h) 包含 9 至 19 的全部奇数，其他边长会使 `BoardSize` 构造抛出 `std::invalid_argument`。每个棋盘都有唯一的中心交叉点（天元），也是[模型旋转位置编码](../../docs/模型架构.md#位置编码与分支缓存)的空间原点。

默认贴 7 目，默认手数上限为 2N²+1，含 pass。只指定贴目仍按尺寸取上限。显式设置的正整数优先，双停与手数上限同手触发时记为双停。

| 边长 N | 天元 | 最后一个落点 | 动作 81 | pass | 默认手数上限 |
| --- | --- | --- | --- | ---: | ---: |
| 9 | E5 | J9（80） | pass | 81 | 163 |
| 11 | F6 | L11（120） | E8 | 121 | 243 |
| 13 | G7 | N13（168） | D7 | 169 | 339 |
| 15 | H8 | P15（224） | G6 | 225 | 451 |
| 17 | J9 | R17（288） | O5 | 289 | 579 |
| 19 | K10 | T19（360） | F5 | 361 | 723 |

用 `env.board_size()` 取得本盘的尺寸。交叉点从 A1 开始，向右数列、向上数行，跳过 I 列。按零起算的 `row * N + col` 编号。每帧 `Board` 有 N² 个交叉点。八对称置换和策略多一个 pass 项，该项保持不动。

| 入口 | 契约 | 实现 | 代表性测试 |
| --- | --- | --- | --- |
| `BoardSize`、`action_id`、`neighbors`、`parse_gtp_vertex`、`format_gtp_vertex` | [动作与坐标](go_action.h) | [邻接和 GTP 转换](go_action.cpp) | [六种尺寸的坐标往返及非法输入](go_action_test.cpp) |
| `BoardSymmetry`、`kBoardSymmetries`、`action_permutation` | [八种棋盘对称](go_action.h) | [原动作到新动作的置换](go_action.cpp) | [逐种核对 B3、天元、全部交叉点与 pass](go_action_test.cpp) |
| `GoEnv`、`play`、`is_legal`、`legal_actions`、`resign`、`result` | [棋规与结果](go_env.h) | [落子、提子、超级劫和面积计分](go_env.cpp) | [从空盘实走的棋规用例](go_env_test.cpp) |
| `board`、`board_history`、`to_play` | [盘面与借用期限](go_env.h) | [历史的提交](go_env.cpp) | [根观测使用方](../go_observation/README.md) |

## 两种合法着枚举

`GoEnv(rules)` 默认用 `BoardImpl::Reference`，对每个动作独立调用 `is_legal`。传入 `BoardImpl::Fast` 时，只替换 `legal_actions` 对空点的判断。两版仍按动作编号输出，停一手排在最后。

例如轮到黑棋，D4 为空，旁边有空点，黑棋从未占过 D4。落下后至少有一口气，且历史上没有任何盘面在 D4 有黑子，可以直接收录。只在非终局使用这个充分条件。被提的点保留曾占标记，停一手不改标记。不满足条件时仍按原版试走、提子、判断自杀并逐盘核对位置超级劫。

标记在落子成功后更新，随整个棋局复制。真实落子、计分、单点查询和独立复盘继续走完整规则。[六尺寸逐手对照](go_env_test.cpp) · [跨八帧的分支回提](../search_move/search_move_test.cpp)

## 走一盘五手棋

```cpp
#include "go_env/go_env.h"
#include <iostream>

int main() {
    xiaqi::GoEnv env({xiaqi::kBoard9});
    for (auto vertex : {"A2", "A1", "B1", "pass", "pass"}) {
        const auto action = env.board_size().parse_gtp_vertex(vertex);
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

换成 `xiaqi::GoEnv env({.board_size = xiaqi::BoardSize{13}, .max_moves = 6});`，相同着法输出 `5 1 162`。保存时用 `env.rules()` 读取本盘实际规则。[逐手保存和重放测试](../game_replay/game_replay_test.cpp)

按[根目录构建说明](../../README.md#构建和测试)编译后，运行 `docker compose run --rm -T dev ctest --test-dir build -L go_env --output-on-failure`。
