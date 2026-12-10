# MCTS 搜索树

`SearchTree` 管理一个真实根的 CPU 搜索统计。调用方提供合法动作和根预测，随后用 `next_leaf()` 取动作前缀，用 `complete_leaf()` 回填该叶的策略与胜负价值。根初始化结束时访问数为零。每次回传到根边消耗一次预算。CMake 目标和 CTest 标签均为 `mcts`。 [头文件契约](search_tree.h) · [PUCT 与回传实现](search_tree.cpp) · [代表性测试](search_tree_test.cpp)

## 三次模拟

```cpp
#include "mcts/search_tree.h"
#include <iostream>

int main() {
    using namespace xiaqi;
    SearchPrediction root;
    root.priors[0] = 0.6f;
    root.priors[1] = 0.4f;
    SearchTree tree(std::array{0, 1}, root, {.budget = 3, .max_depth = 2});
    while (auto request = tree.next_leaf()) {
        SearchPrediction leaf;
        leaf.priors[1] = 1;
        if (request->size() == 2) {
            leaf.value = 0.8f;
        } else if (request->front() == 0) {
            leaf.value = 0.6f;
        }
        tree.complete_leaf(request, leaf);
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
| `[1,1]` | +0.8 | 两层换号后根收到 +0.8，边 1 的均值为 +0.4，访问 2 次 |

真实根在合法动作上归一化，想象节点可以再次选择同一落点。PUCT 使用父节点执子方的原始平均回报，同分时按先验降序、动作编号升序选边。到达深度上限的节点只评估一次，此后每次抵达都用已存价值回传。 [公式与视角](<../../MuZero 相关文档/搜索树与 PUCT.md#puct-怎么选动作>)

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L mcts --output-on-failure`。

合批调用方在 `next_leaf()` 返回非空请求后调用 `pending_nodes(request)`，取得独立的祖先编号数组和拟分配子节点编号。ROOT 编号为 0，节点按本手成功回填的顺序编号。传入错树或已回填的请求会抛出异常。树上的编号用来查本盘的 KV 槽，树本身只保存 CPU 搜索状态。[公开声明](search_tree.h) · [合批推理](../selfplay/README.md)
