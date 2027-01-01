# 真实模型自对弈

一次 `SelfPlay` 任务按 `options.rules.board_size` 固定[一种尺寸](../go_env/README.md#棋盘尺寸与动作)，默认 9 路。探测起点须与任务同尺寸。单盘评估器通过 [observation_board_size](../go_observation/README.md) 读取观测尺寸，策略和原始 logits 均有 N²+1 项。完局从真实环境取得本盘尺寸、贴目和生效的手数上限。[尺寸校验与完局复盘测试](selfplay_test.cpp)

引擎按[本次请求的尺寸](../engine/README.md#按请求选择采棋尺寸)选取整套参数。[`SelfPlay::options()`](selfplay.h) 返回任务实际使用的只读配置，包含本次认输覆盖项。任务结束后，下一次请求从实验配置重新取值。[参数继承](../engine/settings_test.cpp) · [切换与中断](../engine/multi_selfplay_test.py)

`model_root_evaluator(model)` 可直接传给现有的 `search_and_play`。它编码真实根或新段起点的观测，叶回调复用该段的 H₀，按完整前缀重算动力学，只为末位运行预测网络和双头。适配器沿动作轴做 softmax，把整批先验和价值一次传回 CPU，复盘时另保留原始 logits。价值采用末位轮到一方的视角。[接口](selfplay.h) · [单盘与合批实现](selfplay.cpp) · [搜索与实走](../search_move/README.md)

搜索树在收到全动作 FP32 softmax 后筛选合法边。若所有合法先验均下溢到零，沿用均匀分配。例如非法动作分数为 120、两个合法动作分数为 0 和 −2 时，两条边各得 0.5。在合法子集单独归一化时约为 0.881 和 0.119。[极端输入对照](selfplay_test.cpp)只验证这个边界，未测量训练中出现的频率。

`SelfPlay::advance` 每轮给每盘可运行的棋一次推理机会。需要编码的棋局可以[跨轮等待](#跨盘合批)，其余棋局继续搜索。默认 `segment_length=5, max_depth=0`，每五手用完整分支观测建立局部 ROOT，直到棋规终局或本手预算耗尽。显式正深度设置整树上限，段长必须为正。预算、根噪声和实走使用独立的随机流，每手释放树。[单手重放](../search_move/README.md) · [搜索树](../mcts/README.md)

```cpp
std::mt19937_64 seeds(42);
xiaqi::SelfPlayOptions options;
options.rules = {.board_size = xiaqi::BoardSize{13}, .max_moves = 6};
options.parallel_games = 2;
options.batching.encoder_batch_size = 2;
options.batching.decoder_batch_size = 1;
options.search.fixed_budget = 8;
options.search.max_depth = 0;
options.search.segment_length = 5;
xiaqi::SelfPlay task(model, options, 3, model_step, 1, seeds);
while (task.completed() < 3) {
    task.advance([](xiaqi::FinishedGame game) {
        std::cout << game.local_id << '\n' << game.record.record_text << '\n';
    });
}
```

调用方在任务存活期间独占模型及种子源。每盘使用独立 RNG，每手通过 `draw_search_limits` 抽预算，两条推理路径均复用 `finish_search_move`。任务内换根或新局接替时复用同一物理槽，任务结束时整池析构。完成一盘即向同步回调交付棋谱，数据库分配的 `game_id` 在 Python 确认 COMMIT 后才可用于回填。[引擎任务与回执](../engine/README.md) · [逐盘交付](../../xiaqi/collection.py)

## 切换实现与计时

在 [SelfPlayOptions](selfplay.h) 里分别设置 [棋盘枚举](../go_env/README.md#两种合法着枚举)、[根选边](../mcts/README.md#两种选边顺序)和[推理缓存](../model/README.md#分支推理与槽位)。自对弈和固定局面探测共用选项。手工提供探测起点时，须用相同的棋盘实现构造。独立换色评测和棋谱复盘沿用原规则和全量选边。

开启 `profile_search` 后，`legal_calls.root` 和 `legal_calls.leaf` 区分实际运行的参考与快速枚举。`play_calls` 分开统计实走和试走的落子手数。快速版另计待查空点和直接收录数。主机时间 `search_cpu_ms.replay` 含试走空间重置、复制、试走、枚举、换段观测和结果交接，整盘结束时释放的工作区不在其中。它覆盖 `rule_timing_ms`，两者不能相加。正常测速关闭分项计时。[完整回执](../engine/协议.md#合批统计)

## 跨盘合批

[SelfPlay](selfplay.h) 持有每盘的真实局面、搜索树和当前叶。[InferenceBatches](batching.h) 只在一次固定权重、固定尺寸的任务内调度。一次 `advance` 是一轮，可能包含多次模型前向。执行线程在轮与轮之间处理停止请求。

1. **开局。** 先按实际开局数逐盘编码。比如有 5 个不同起点，表征批量上限为 2，先算 2、2、1 行。全部就绪后，若动力学和预测的批量上限为 3，再算 3、2 行。空盘也各占一行。
2. **收集。** 每个未排队的槽提交至多一项请求。棋规终局直接回传。对真实换根、补位新局、搜索换段或后缀，先用 [EncoderCache::lookup](encoder_cache.h) 查该盘一次。命中行当轮就绪，未命中行按到达顺序排队，等待期间不重复记轨迹。
3. **编码。** 每轮收齐后检查队列。达到实际门槛、最早请求等满规定轮数、没有其他盘能继续，满足任一项就用 `encode_pending` 按上限分批算完当前队列。补位参与普通排队。新请求不重置旧请求的等待轮数。
4. **解码。** 按真实根、真实根后缀、段起点和段内后缀分组，各按 `decoder_batch_size` 切批。已就绪的同类请求当轮算完，不补虚拟棋局。各行只生成一张预测棋盘，按槽把结果交回原棋局。

轮数统计主动让出的推进机会。比如有 1 项等待，另 7 盘一直能命中缓存，默认最多让它们先推进 8 轮。每盘停在自己的待回填叶，只有回传后才能选下一个叶。该盘换手或换局前必须完成编码，解码时才借用动作与祖先，并由[分支推理](../model/README.md#分支推理与槽位)核验根句柄。中止时整个任务一起释放，已交付完局保留。

[调度实现](batching.cpp) · [非空开局、等待与逐盘对照](batching_test.cpp) · [非恒定权重、换槽、淘汰与完整前缀对照](../engine/multi_selfplay_test.py) · [配置与示例](../../xiaqi/README.md#自对弈推理合批) · [回执统计](../engine/协议.md#合批统计)

## Encoder 缓存与认输

自动认输请求的 `resign_allowed` 使用本次开局序号，预抽名单覆盖随机豁免概率，未入选盘强制完局。指定名单不推进根噪声随机流。实际认输与试算仍共用同一份连续计数实现。[自动策略](../../xiaqi/README.md#自动认输) · [名单测试](selfplay_test.cpp)

若要同时评估认输阈值，可设置 `options.trial_resign = true`，完局后用 `task.trial_report()` 查询全部自然完局及随机豁免子集。真实认输与试算共用 `ResignStreak`，各自维护黑白计数。例中共有 3 盘，设 `options.review_games = {0,2}` 时，第 1 和第 3 盘的 `FinishedGame::review` 附带逐手搜索快照。两项均在构造任务前设置。[试算契约](resignation.h) · [计数实现](resignation.cpp) · [先验、原始 logit 和试算用例](selfplay_test.cpp) · [事件字段](../engine/协议.md#复盘与认输试算)

`EncoderCache` 是一次固定权重任务内的按盘缓存。只保留独立的 FP32 `H₀` 行，以完整输入字节判等。每手保护真实根，换局清空，训练或重新加载权重后新建任务。`encoder_cache_bytes` 是非负字节上限，缺省 256 MiB，0 关闭。按需存储，不预分配整笔预算。

**CUDA 预算。** 自对弈与 `search_probe` 先把优化器转到 CPU，按实际盘槽数和该尺寸最大预算检查[固定池](../model/cache_budget.cpp)。扣除运行余量与前向预留后放不下时，先归还闲置块并重测。仍放不下或分配固定池时显存不足，报告原因并改用完整前缀。父链、槽号或句柄错误直接报错。

固定池就位后再核对 H₀。[预算计算](encoder_cache.cpp)从设备空闲显存扣除 `forward_reserve_bytes`（默认 1 GiB）和 2 GiB 运行余量，最低为零，再取与配置上限的较小值。如果额度受限而配置本可让每槽至少放一行，尝试一次归还分配器闲置块，用重新测得的空闲量计算最终额度。已分配给活跃张量的内存不会计入可用空间。

**实际容量。** 按本次槽数（请求盘数与并发上限的较小值）均分字节。每槽能存的行数向下取整，单行大小由 [SearchInference](../model/search_inference.h) 的 FP32 输出形状决定。即使总额度为正，每槽仍可能不足一行，此时直接推理。调度器可在[首次推理前获得预算](../engine/协议.md#采集与导入)。

正式配置的总上限为 2 GiB，32 盘均分、9 路每行 167,936 字节时每盘最多 399 行。只保留本手，按 FIFO 淘汰并保护真实根。缓存随采棋任务释放，训练前向与反向不使用它。方案 A 的逐节点 K/V、最终 Z 和真实根投影另计。退出本手后释放根句柄，旧分支不可读。[布局与边界](../model/README.md#分支推理与槽位) · [正式规格满载用例](latent_load_test.cpp)。`cache_across_moves` 打开同局跨手保留，`cache_lru` 切换至 LRU，`trace_encoder` 在完局事件附带逐盘输入 ID 轨迹。[缓存契约](encoder_cache.h) · [缓存实现](encoder_cache.cpp) · [命中与上限测试](selfplay_test.cpp) · [缓存测量](../../docs/实验记录.md#缓存与吞吐)

正式自对弈在真实根按合法动作数 n 混入 25% 的对称 Dirichlet 噪声。总浓度 10，9 路空盘 n=82 时每项约 0.122，n=40 时每项 0.25。这样在候选变少时仍保持相同的总浓度，原先验占 75%。树只在首次选边前混合一次。单候选时先验已经是 1。低层确定性测试默认不加噪声。

`resign_enabled` 默认关闭。开启后每局以 `resign_disable_probability`（0.1）抽一次整局豁免。其余对局在当前方搜索胜负均值 `search_value()` 严格小于 `resign_threshold`（−0.95）的连续 `resign_turns`（3）个己方回合后认输。另一方独立计数，回到阈值即清零。最后这个根计入回传总数，此前实走保留原始访问次数，胜负由棋规给出。[完局与回传协议](../engine/协议.md)
