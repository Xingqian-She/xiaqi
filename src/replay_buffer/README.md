# 内存经验池与批次采样

从 `ReplayBuffer::add_games` 导入已提交的棋谱，用 `status` 查询开训门槛，再用 `sample_batch` 取得 CPU 训练批次。导入复用[整盘复盘](../game_replay/README.md)，每个抽中的起点复用[连续训练窗口](../training_window/README.md)。CMake 目标为 `replay_buffer`。[公开契约和批次字段](replay_buffer.h) · [实现](replay_buffer.cpp) · [导入、淘汰及批次测试](replay_buffer_test.cpp)

每个池构造时绑定一种 `BoardSize`，先逐盘核对尺寸再去重。尺寸不符的棋谱以 `board_size` 拒绝，既不登记新 ID，也不改变池内留存。`TrainingBatch.board_size` 沿用池的尺寸，观测为 `[B,18,N,N]`，策略目标为 `[B,K+1,N²+1]`。

## 多个尺寸共用棋谱库

用 `ReplayPools` 管理一个实验的池。按配置建立互异的尺寸，用 `add_game` 按棋谱尺寸逐盘分发，再通过 `at(size)` 借用只读的单池接口。下面的 `records` 是来自同一数据库、可以混排的 `GameRecord` 序列。

```cpp
using namespace xiaqi;
const std::array specs{ReplayPoolSpec{kBoard9, {8, 4}}, ReplayPoolSpec{BoardSize{13}, {3, 2}}};
ReplayPools pools(specs);
ImportReport report;
for (const auto& record : records) pools.add_game(record, report);
const auto& pool = pools.at(kBoard9);
const auto state = pool.status();
if (report.rejected.empty() && state.ready && state.window_count >= 4) {
    std::mt19937_64 rng(42);
    auto batch = pool.sample_batch(4, 2, rng);
}
```

同一 `game_id` 只能被一个尺寸接收。已接收 ID 即使淘汰后，同尺寸重送仍算重复，换尺寸重送会被拒绝。未声明的尺寸也会被拒绝。每个池独立执行下方的整盘淘汰和抽样规则。导入和抽样时由调用方同步访问，只有抽样会消费调用方传入的随机流。

`retained_games()` 按 ID 从小到大复制留存的 `(game_id, move_count)`，包含零手棋。每盘的起点为 `t = 0 … move_count - 1`。这份明细可用于检查未就绪池，已就绪池还能用固定种子全抽对照 `TrainingBatch.starts`。[多池乱序与淘汰用例](replay_buffer_test.cpp) · [引擎状态查询](../engine/协议.md#状态查询) · [多池配置与回填](../../xiaqi/README.md#多个经验池共存)

## 单池导入与抽样

```cpp
#include "replay_buffer/replay_buffer.h"
#include <array>
#include <iostream>

int main() {
    xiaqi::ReplayBuffer pool(xiaqi::kBoard9, {.target_windows = 8, .min_train_windows = 2});
    const std::array records{xiaqi::GameRecord{
        .game_id = 7, .rules = {xiaqi::kBoard9}, .move_count = 2,
        .black_result = -1, .record_text = "81 81:100\n81"}};
    const auto imported = pool.add_games(records);
    if (!imported.rejected.empty() || !imported.status.ready) {
        return 1;
    }
    std::mt19937_64 rng(42);
    const auto batch = pool.sample_batch(2, 3, rng);
    std::cout << imported.status.window_count << ' ' << batch.actions.size(0) << ' '
              << batch.actions.size(1) << '\n';
}
```

示例输出 `2 2 3`。每个原始起点在全池中等概率，批内无放回，默认使用恒等变换。正式训练用第四个参数显式开启八对称。例如混合预算下可这样取批次。

```cpp
const auto mixed = pool.sample_batch(2, 3, rng, {.augment_symmetries = true, .min_policy_visits = 600});
```

固定预算训练也开启增强，将 `min_policy_visits` 设为 1。起点抽完后，每行独立等概率抽一个变换，使用调用方传入的同一随机数引擎。`starts[b]` 给出 `(game_id,t)`，用 `symmetries[b]` 和相同访问门槛调用确定性窗口即可逐行复核。批次包含策略和胜负标签以及各自的掩码，张量在棋局淘汰后仍可使用。 [字段和采样契约](replay_buffer.h) · [窗口示例](../training_window/README.md)

`target_windows` 计量目标起点数。只要去掉当前最小 `game_id` 的整盘后仍能达到目标，池就淘汰该盘。例如目标为 5，最新两盘各有 3 手，池会保留这两盘的全部 6 个起点。零手认输按整盘接收，贡献零个起点。`status().ready` 表示起点总数已达 `min_train_windows`。

导入回执按输入顺序分别列出首次通过的 ID、已接收的重复 ID 和带位置、原因的拒绝记录。被拒绝的 ID 可修正后重试。淘汰释放整盘数据，已接收 ID 保留至池销毁。

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L replay_buffer --output-on-failure`。
