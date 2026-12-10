# 真实模型自对弈

`model_root_evaluator(model)` 可直接传给现有的 `search_and_play`。它在每手开始时编码真实盘面并准备策略 K，叶回调复用该根，对完整动作前缀读出末位 logits 和胜负值。策略按动作轴取 softmax，价值采用末位轮到一方的视角。分差头只用于训练和数值对照。[接口](selfplay.h) · [单盘与合批实现](selfplay.cpp) · [搜索与实走](../search_move/README.md)

`SelfPlay` 持有一次采集任务的棋局及推理槽位。每次 `advance` 先合批待建的真实根，否则从每盘取至多一个新叶合批。同一盘的请求按树内编号回写。访问深度上限的旧节点由 PUCT 直接回传已知价值。每手搜满预算后，保存原始非零访问次数，用实走温度选着，再让 `GoEnv` 判终局。双停与达到手数上限均按面积计分。每个真实根的 Encoder、根准备各执行一次。[PUCT](../mcts/README.md) · [分支缓存](../model/README.md#分支推理与槽位) · [双停、手数上限与分差隔离测试](selfplay_test.cpp)

```cpp
std::mt19937_64 seeds(42);
xiaqi::SelfPlayOptions options;
options.parallel_games = 2;
options.search.fixed_budget = 8;
xiaqi::SelfPlay task(model, options, 3, model_step, 1, seeds);
while (task.completed() < 3) {
    task.advance([](xiaqi::FinishedGame game) {
        std::cout << game.local_id << '\n' << game.record.record_text << '\n';
    });
}
```

调用方在任务存活期间独占模型及种子源。每盘使用独立 RNG，每手通过 `draw_search_limits` 抽预算，两条推理路径均复用 `finish_search_move`。任务内换根或新局接替时复用同一物理槽，任务结束时整池析构。完成一盘即向同步回调交付棋谱，数据库分配的 `game_id` 在 Python 确认 COMMIT 后才可用于回填。[引擎任务与回执](../engine/README.md) · [逐盘交付](../../xiaqi/collection.py)
