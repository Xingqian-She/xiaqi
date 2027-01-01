# MCTS 搜索树

`SearchTree` 管理一个真实根的 CPU 搜索统计。调用方提供合法动作和根预测，随后用 `next_leaf()` 取动作前缀，用 `complete_leaf()` 回填该叶的合法动作、策略先验和胜负价值。根初始化结束时访问数为零。每次回传到根边消耗一次预算。CMake 目标和 CTest 标签均为 `mcts`。 [头文件契约](search_tree.h) · [PUCT 与回传实现](search_tree.cpp) · [代表性测试](search_tree_test.cpp)

每棵树在构造时接收本手的 [BoardSize](../go_env/README.md#棋盘尺寸与动作)。`SearchPrediction(size)` 创建 N²+1 项零先验，调用方至少将一项设为正数。根和叶的预测宽度都须符合 `size.action_count()`，合法动作必须属于本盘。宽度、编号错误或重复动作会抛出 `std::invalid_argument`。[搜索入口检查](../search_move/search_move.cpp)

## 两种选边顺序

构造时最后一项可选 `MctsSelection::Full`（默认）或 `MctsSelection::RankedRoot`。两者使用同一套打分、并列裁决和回传。前者遍历所有合法边，后者仅在第一次选边前为真实根排一次序，此时已完成可选的混噪。树内其他节点仍逐边打分。

未访问边的价值初值相同，探索系数非负，分数随先验单调不减。因此按先验降序、动作编号升序排列，每次新访问的一定是排在最前面的未访问边。已访问边始终连成一段，只需比较这段和紧跟的一条边。例如 82 招中已试过 5 招时，下次打分 6 次。所有招仍可选。对外返回的根边快照按动作编号恢复原顺序，实走抽样和访问标签保持一致。[逐次对照](search_tree_test.cpp)

## 三次模拟

```cpp
#include "mcts/search_tree.h"
#include <array>
#include <iostream>

int main() {
    using namespace xiaqi;
    const BoardSize size{13};
    SearchPrediction root{size};
    root.priors[0] = 0.6f;
    root.priors[1] = 0.4f;
    SearchTree tree(size, std::array{0, 1}, root, {.budget = 3, .max_depth = 2});
    while (auto request = tree.next_leaf()) {
        SearchPrediction leaf{tree.board_size()};
        const auto next = request->back() == 1 ? 2 : 1;
        leaf.priors[next] = 1;
        if (request->size() == 2) {
            leaf.value = 0.8f;
        } else if (request->front() == 0) {
            leaf.value = 0.6f;
        }
        tree.complete_leaf(request, leaf, std::array{next});
    }
    for (const auto& edge : tree.root_edges()) {
        std::cout << edge.action << ' ' << edge.visits << ' ' << edge.mean_value << '\n';
    }
}
```

| 请求前缀 | 叶执子方价值 | 回传后的根边 |
| --- | ---: | --- |
| `[0]` | +0.6 | 边 0 得到 −0.6，访问 1 次 |
| `[1]` | 0 | 边 1 得到 0，访问 1 次 |
| `[1,2]` | +0.8 | 两层换号后根收到 +0.8，边 1 的均值为 +0.4，访问 2 次 |

非终局用 `complete_leaf(request, prediction, legal)` 在合法动作上归一化先验。终局用 `complete_terminal(request, value)` 提交下一执子方的胜负（−1、0、+1）。相同胜负在搜索中具有相同回报。终局和已评估的深度上限节点再次被访问时直接回传。

`root_value()` 是网络初值。`search_value()` 是根边按访问次数加权的平均胜负。选边使用父方视角的边均值加探索项，同分时依次取较高先验、较小动作编号。[公式与视角](../../docs/搜索与训练.md#puct-与价值回传)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L mcts --output-on-failure`。

抽样时可向 `mix_root_noise` 传入 `RootPolicy*`，取得合法候选的混合前先验和本次实际抽到的噪声。搜满后、销毁树前调用 `visited_action(action)`，得到已访问入边的统计与子节点最初估值的副本。入边均值属于根执子方，子节点原值属于下一方。规则终局有单独标志。[公开契约](search_tree.h) · [搜索树实现](search_tree.cpp) · [取值和视角测试](search_tree_test.cpp)

`max_depth=0` 表示整树不限深度。每次回传最多新建一个节点，深度直方图可按回传预算分配。棋规终局和显式正深度上限都可直接复用已保存的叶值。重编码只影响评估上下文，`SearchTree` 始终从同一个真实根选路和回传。[分段和终局示例](../search_move/README.md#手算深层回传)

合批调用方在 `next_leaf()` 返回非空请求后调用 `pending_nodes(request)`，取得独立的祖先编号数组和拟分配子节点编号。ROOT 编号为 0，节点按本手成功回填的顺序编号。传入错树或已回填的请求会抛出异常。树上的编号用来查本盘的 KV 槽，树本身只保存 CPU 搜索状态。[公开声明](search_tree.h) · [合批推理](../selfplay/README.md)
