# 潜空间模型验收

本次检查覆盖潜空间模型的接入、数值、续训和满载验证。采用[正式三网络](../../模型架构.md)、整窗反向、每五手重新观察棋盘和[推理缓存 A](../../../src/model/README.md#分支推理与槽位)。仍用原有 GoEnv 和 MCTS。未改变棋规、选边、终局计分或训练标签的含义。

**能否分次训练。** 正式网络两次启动完成 64 盘、5,715 手和 3 次更新。第二个进程接着完成第 2 步，随后用新权重采棋。另一个进程只加载第 2 步的纯权重，完成一局并独立复盘。数据只说明流程、数值和资源边界，不用于推断棋力。

**能否装下。** 本机 16 GiB 显卡上，缓存 A 三次写满全部 19,232 个槽和每盘 399 行 H₀，未回退。正式短测每块 32 个窗口，整窗训练峰值已分配约 4.69 GiB，保留整窗反向。这次使用参考棋盘，没有采用按手反向或缓存 B。快速棋盘与 CUDA 图后续的测量见[自博弈加速验收](../自博弈加速/README.md)。

**测量环境。** 2026-12-31，基线 `e80ade40d58aa1e6f4546b92d7a6501d1f7aa0ae`，Ryzen 9 7945HX3D，RTX 4090 Laptop GPU（16,376 MiB，驱动 616.87），Docker 开发镜像，Release，PyTorch 2.13.0+cu132，FP32，`OMP_NUM_THREADS=1`。新旧流程在不同实验中运行。完整快照和纯权重使用 [XIAQI-7](../../../src/checkpoint/README.md#文件格式与发布)，旧实验请保留对应代码读取。

选型时的[原型短测](原型选型.md)使用合成输入，另列预测层数、宽度与投影复用的对照。

## 核对依据

在宿主机运行 `python launch.py test`，181 项 CTest 全部通过，用时 438.98 秒。包括 CPU / CUDA 的模型、分支推理、训练及恢复测试，引擎协议、采棋和评测流程也在其中。下文的正式模型满载测试单独执行。

| 核对项 | 实际检查 |
| --- | --- |
| 换模型前 | 原版 86 个相关 CTest 用例通过，耗时 28.13 秒。隔离短局先完成 1 步，再续 2 步，累计 4 盘，模型步与计划步均为 3，`doctor --verify` 通过。固定预测下的访问和回传继续按[手算用例](../../../src/mcts/search_tree_test.cpp)核对。 |
| 位置、可见范围与层序 | [手算掩码](../../../src/model/dynamics_test.cpp)用 3 组、每组 2 个向量，零点积时两类注意力都读出 2、4、6。改变最后一个可见 V 会改变结果。未来动作、混长行的填充 K/V、另一盘和其他手棋盘不会改变当前有效输出。[相位](../../../src/model/rotary_test.cpp)按手共享，ROOT、CLS 和 pass 的空间相位为 π。 |
| 正式参数与读出 | [表征](../../../src/model/encoder_test.cpp) 43,362,816，动力学 25,842,176，预测含双头 8,658,176，共 77,863,168。核对双卷积残差、落点和末位 pass 取址、执子方价值、八对称以及六种尺寸的[逐前缀 Z 和双头](../../../src/model/policy_test.cpp)。 |
| 训练 | [两池手算](../../../src/training/joint_step_test.cpp)中 13、19 路的策略数为 6、2，胜负数为 10、8。清零末层得到总损失 `(6 ln 170 + 2 ln 362) / 8 + 1 ≈ 6.324760`。非零权重下逐项核对整批和分块梯度、全步分母、裁剪、一次更新，分开验算 H₀ 的直达梯度和经 Z 的梯度。 |
| 优化与恢复 | [AdamW 分组](../../../src/training/adamw_state_test.cpp)验证 S、ROOT、CLS 零衰减，S 可学习。全步无策略时两个策略专属权重的梯度、衰减和动量都暂停。核对后一池出错后的重试和[同批续训](../../../src/training/trainer_checkpoint_test.cpp)。用旧版基线生成的完整档、纯权重和[旧格式头用例](../../../src/engine/protocol_test.py)核对拒绝加载后原状态仍可用。 |
| 搜索与合批 | 固定预测核对 3、13、25 和 600 次回传、两次换段、终局、深度上限和超级劫。[兄弟分支](../../../src/model/search_inference_test.cpp) ROOT、D4、D4 F6、D4 C6 共读 4 张棋盘。完整重算处理 9 组，A 只算 4 组。[角与天元](../../../src/selfplay/batching_test.cpp)核对命中与待编码行换序、故意只交换 H₀、合法先验，以及淘汰后回旧段。覆盖换手、换局、同一步换权重和过期句柄。 |
| 小模型端到端 | [9、11、13、15、17、19 路](../../../xiaqi/runtime/board_size_test.py)分别新建、续训、按新版本再采棋、复盘与核验。另跑 9 和 19 路联合训练，合计 6 盘、2 步。核对[采棋中断及补采](../../../xiaqi/runtime/collection_test.py)、[完整更新边界](../../../src/engine/protocol_test.py)、[计划恢复](../../../xiaqi/runtime/scheduler_test.py)与[评测](../../../xiaqi/evaluate_test.py)。 |

**中断统计单独核对。** 4 盘中已启动 4 盘、提交 2 盘时停止，恢复后只补 2 盘。另一次已启动 3 盘、提交 1 盘，尚有 1 行编码等待，未命中次数恰比实际编码多 1。恢复后只补开局 0、2、3。排队用例放开人工设置的一层深度上限，避免按新参数反复回传同一个叶。序号用例把根噪声比例设为 1 以隔离随机流。只改测试输入，正式采棋配置不变。

## 9 路正式模型短测

[正式配置](../../../xiaqi/configs/first_train.toml)的网络、搜索、优化器和规则不变。宽度 512，8 头，前馈宽度 1,408，层数 12/6/2，每手 4 个潜向量，价值隐藏宽度 256。9 路贴 7 目，上限 163 手，关闭认输。32 盘并发，快搜 100 次，慢搜 600 次，慢搜概率 25%，策略门槛 600。采训规模按[复现步骤](#复现步骤)缩短。

| 采棋权重步 | 盘数 | 实走手数 | 快 / 慢 | 根回传 | 新叶 | 实际编码 | 单调秒 | 手/秒 | 达标手/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 32 | 2,978 | 2,274 / 704 | 649,800 | 630,807 | 5,837 | 460.86 | 6.46 | 1.53 |
| 2 | 32 | 2,737 | 2,052 / 685 | 616,200 | 589,828 | 4,690 | 472.25 | 5.80 | 1.45 |

独立读取全部入库棋谱，由 [xiaqi.engine.replay](../../../xiaqi/engine/replay.py) 校验合法性、终局、胜负和访问。63 盘双停，1 盘达到手数上限。每批 32 个开局号完整且版本一致。实走中共 1,389 个位置达到门槛，每个只计一次。下表统计实际采样的窗口，策略和胜负各自按全步有效数归约。

| 模型步 / 计划步 | 策略数 | 胜负数 | 策略均值 | 胜负均值 | 总损失 | 裁剪前梯度范数 | 峰值已分配 / 保留 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | 82 | 377 | 4.463946 | 1.011746 | 5.475691 | 6.3961 | 4,767 / 5,388 |
| 2 / 2 | 88 | 376 | 4.410406 | 1.006712 | 5.417118 | 5.5782 | 4,795 / 5,276 |
| 3 / 3 | 88 | 378 | 4.323865 | 0.968839 | 5.292704 | 5.2175 | 4,800 / 7,232 |

每步 64 个窗口，两块各 32 个，ROOT 至第 5 手共 6 列。每步逐头核对各深度有效数之和与加权均值。例如第 3 步策略数依次为 13、13、18、13、12、19，胜负数为 64、64、64、63、62、61。第 1 步正常停止，重启加载同一版本与计划进度，第 2 步导出，最终恢复点为第 3 步、棋谱水位 64。下一步为第 2 轮训练第 2/2 步。`doctor --verify` 通过。

**纯权重。** 在新进程显式加载 `weights/step-000002.pt`，核对版本、模型步和只读限制。从 C3、G7 开局，双方都用 `eval_move`，每手 4 次回传。含开局共 125 手，双停，复盘逐手吻合，黑方净胜 40 目。此处预算只用于验证完整对局。

**时间边界。** 两个进程的运行摘要分别为 493.43、500.98 单调秒，同期系统时间差为 478.17、483.62 秒。吞吐均按单调时钟。只有事件时间戳可用的阶段另列参考值，首进程从 `start` 到首盘入库约 27.17 秒，到首次 `plan_update` 约 465.17 秒，末次更新至 `finish` 约 12.64 秒。续训进程约 10.15 秒完成接续更新，末次更新后约 12.45 秒退出。短测期间也有 CPU 编译工作，单独测速见下文。

## 满载、释放与数值误差

### 先写满分支池和编码缓存

[受控请求](../../../src/selfplay/latent_load_test.cpp)每盘先建立一个真实根，再按 40、80、160、320 个节点构造四层树。32 盘共写入 19,232 个不同节点。最后一批故意将末盘节点从 600 改为 601，验证整批未写，恢复为 600 后成功。逐盘读取末槽，对照完整前缀的 Z 和双头，检查每层 K/V。每盘真实根保持命中，向编码缓存增加不同观测直到 399 行全满，再验证 33 次淘汰与重算。

| 项目 | 计算与实测净占用 |
| --- | ---: |
| 六层动力学自注意力 K/V | 19,232 × 96 KiB = 1,803 MiB |
| 最终 Z | 19,232 × 8 KiB = 150.25 MiB |
| 真实根交叉注意力 K/V | 32 × 1,968 KiB = 61.5 MiB |
| 固定池合计 | 2,112,618,496 字节 = 2,014.75 MiB |
| 另计 H₀ | 32 × 399 × 164 KiB = 2,044.875 MiB |

**分离常驻开销。** 最初从冷进程直接压测，首次释放后比压测前多 8.125 MiB。单独在建立任何搜索缓存之前做一次 CUDA 矩阵乘，已分配量从 303.02 增至 312.02 MiB，再跑无缓存网络前向仍为 312.02 MiB。分配顺序不同，冷启动增量也有差异。以下在无缓存前向后取基线，保留任务释放前后已分配字节严格相等的断言。

| 压测时机 | 设备空闲 GiB，开始 / 满载 / 释放 | 已分配 MiB，开始 / 峰值 / 释放 | 分配器保留 MiB，峰值 / 释放 |
| --- | --- | --- | --- |
| 未训练 | 14.21 / 9.70 / 9.70 | 312.02 / 4,795.57 / 312.02 | 5,064 / 5,064 |
| 一次更新后 | 7.94 / 6.18 / 6.18 | 320.15 / 4,803.69 / 320.15 | 8,650 / 8,650 |
| 两次更新后 | 6.18 / 6.18 / 6.18 | 320.15 / 4,803.69 / 320.15 | 8,650 / 8,650 |

每次更新用 32 个窗口，随后把优化器状态移回 CPU。每轮实际编码 12,801 行，均使用 A。三轮共 682 个断言通过。保留量包含已分配量，释放张量后分配器仍可持有空闲块。另用[过大的前向预留](../../../src/engine/multi_selfplay_test.py)触发预检回退，检查实际模式、原因和回传次数。未在设备上人为制造分配器 OOM。

### 再重放相同的叶请求

同一套随机权重、相同 H₀ 和同一批树请求。先预热，再轮换三种模式的执行次序，取三轮中位数。计时包括真实根投影、各叶的动力学和预测，排除表征、分配固定池、棋规和回传。每种模式均读 19,232 张棋盘。

| 模式 | 根投影行 | 动力学有效组 | 三轮秒 | 中位秒 | logits / 价值最大绝对误差 |
| --- | ---: | ---: | --- | ---: | --- |
| 完整前缀 | 19,232 | 81,952 | 7.688 / 7.651 / 7.967 | 7.688 | 0 / 0 |
| 只复用真实根投影 | 32 | 81,952 | 6.376 / 6.344 / 6.342 | 6.344 | 0 / 0 |
| A | 32 | 19,232 | 6.503 / 6.527 / 6.587 | 6.527 | 2.68×10⁻⁷ / 1.12×10⁻⁷ |

逐元素对照完整前缀，`rtol=1e-4`、`atol=1e-5`，105 个断言通过。在每一批内所有行都等长的这组请求上，只复用根投影最快。A 减少了有效组，但仍需收集、排列和写回历史。这里不能把全部收益归于逐节点 K/V 和 Z。

### 32 盘各 600 次真实回传

[固定局面探测](../../../xiaqi/search_benchmark.py)用 32 个不同的合法非终局前缀。四个探测实验和短测导出的第 0 步模型段各为 311,532,928 字节，复算 CRC 通过，SHA-256 均为 `fe9590dee6cdaf87ef5c161e95d26d21bd2b8b8ca9c5bad59e3d2ef1701e678b`。每种模式预热一次，再分别计时三次。逐盘 `probe_backups` 均为 600，合计 19,200。每次有 19,170 个非终局新叶，加真实根共读出 19,202 张棋盘。只有 32 行实际编码，H₀ 命中率 99.83%，平均每批编码 32 行、预测 31.95 行。没有换段或编码等待轮次。

| 请求和实际模式 | 有效 / 补齐动力学组 | 三轮秒 | 中位秒 | 回传/秒 | 峰值已分配 / 保留 MiB |
| --- | --- | --- | ---: | ---: | ---: |
| 完整前缀 | 55,171 / 4,995 | 7.989 / 8.190 / 8.266 | 8.190 | 2,344 | 474 / 510 |
| A | 19,202 / 0 | 7.105 / 7.662 / 7.176 | 7.176 | 2,676 | 2,491 / 2,526 |

A 复用了 19,170 行根投影，临时历史仍有 4,995 个补齐组。两种模式任务释放后均约 311 MiB 已分配，未回退。

另起进程打开 `profile_search`，预热后单测一次。下表为毫秒，网络按 CUDA 事件计，棋规和等待按主机计。各行等待可以重叠，子项与外层前向嵌套，不能相加代替整场时间。

| 模式 | 表征 | 根投影 | 动力学 | 预测 | 收集 | 写回 | 棋规 | 累计行等待 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整前缀 | 16.9 | 1,185.1 | 3,550.9 | 2,335.6 | 0 | 0 | 300.6 | 2.7 |
| A | 16.8 | 2.0 | 3,949.9 | 2,311.9 | 53.4 | 72.1 | 325.3 | 2.5 |

## 预热后的整盘对照

[整盘基准](../../../xiaqi/benchmark.py)两种模式各用一个新实验。配置只相差 `use_kv_cache`。种子 42，先预热一轮固定局面，再用相同的两个采集序号各走 32 盘。两组都使用第 0 步权重，结束后才训练 2 步。计时从发出采棋请求到整组入库和收尾完成，独立复盘另计。关闭分项诊断。按两个完整组的合计手数除以合计单调秒计算。

**在这台机器和这组配置上，A 为 6.29 手/秒，完整前缀为 5.75 手/秒，实走吞吐高 9.38%。** 两种模式的固定池相差 2,014.75 MiB。每秒根回传分别为 1,389 与 1,270，新增达标策略局面分别为 1.52 与 1.39 个/秒。每种模式只测了两组，先测 A 再测完整前缀，结果不能外推到不同硬件、权重或搜索深度。缺少同机同条件下 `release/v2` 每手 400 次模拟的整盘数据，无法判断是否达到其 80% 的参考速度。

| 模式 / 组 | 实走 | 快 / 慢 | 根回传 | 秒 | 手/秒 | 最后四盘 / 最后一盘秒 | 峰值已分配 / 保留 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / 1 | 2,978 | 2,274 / 704 | 649,800 | 460.78 | 6.46 | 78.43 / 4.83 | 2,491 / 2,596 |
| 完整前缀 / 1 | 2,978 | 2,274 / 704 | 649,800 | 492.11 | 6.05 | 82.99 / 5.28 | 474 / 578 |
| A / 2 | 2,668 | 2,008 / 660 | 596,800 | 436.78 | 6.11 | 117.91 / 10.27 | 2,491 / 2,596 |
| 完整前缀 / 2 | 2,668 | 2,008 / 660 | 596,800 | 489.63 | 5.45 | 133.69 / 11.82 | 474 / 578 |

最后四盘的时间从已提交 28 盘起算，包括最后一盘。两组相加，约占各自总时长的 22%。用开启分项诊断的固定根时间或满 32 行的前向时间代替整场，都会漏掉收尾影响。

以下计数按组配对。两边新叶和各深度回传数相同。编码与预测的批量直方图、编码等待轮数分布也相同。所有请求模式与实际模式一致，H₀ 额度为每盘 399 行。编码等待上限为 8 轮，达到上限的行数分别为 2,546、2,316。

| 组 | 新叶 | 新段 ROOT | 实际编码 / 命中率 | 每批编码 / 预测行 | 平均等待轮 | 第 4 / 5 手回传 | A 复用根投影 |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 630,807 | 2,859 | 5,837 / 99.08% | 2.26 / 15.04 | 4.77 | 14,801 / 3,490 | 627,673 |
| 2 | 579,168 | 2,039 | 4,707 / 99.19% | 2.10 / 13.94 | 5.05 | 12,387 / 2,891 | 576,668 |

整树深度包含换段前的路径。A 实算 1,215,621 组，动力学不算填充组，读取历史时有 756,800 个补齐组。完整前缀实算 3,640,907 组，另有 756,778 个补齐组。两组采棋合计 5,646 手，其中 1,364 手达到门槛。若以每手为起点各展开一次，重复覆盖后有 7,939 个策略标签和 33,236 个胜负标签。

| 模式 | 采棋秒 | 第 1 / 2 步更新秒 | 采棋加更新秒 |
| --- | ---: | ---: | ---: |
| A | 897.55 | 0.733 / 0.422 | 898.71 |
| 完整前缀 | 981.74 | 0.765 / 0.440 | 982.94 |

加总排除建库、预热、回填、探测和保存等开销。每步仅 64 个窗口，不能代表正式 4,096 个窗口的时间。更新后各探测一次，重新启动并验证回填结果相同。基准快照模型步 2、棋谱水位 64，按[基准约定](../../../xiaqi/README.md)不推进计划步。

### 逐手访问核对

按采集序号和开局号配对，复盘两边 128 份记录。两组 64 对棋局的每一手实走选择都相同。5,646 个位置中，5,645 个位置的完整访问记录也相同。唯一的差异出现在第 2 组、从 0 起算的开局号 2、第 13 手。动作 48（D6）在 A 和完整前缀中分别为 17 和 16 次，动作 65（C8）分别为 10 和 11 次。两边总访问均为 600，均实走动作 68（F8），实走边访问均为 57。第 1 组 A 的 32 盘记录还与正式短测首批逐字一致。

**定位唯一不同的访问。** 第 2 组第 2 号开局的实走前缀是 `[24,64,17,36,78,4,54,22,8,31,7,3]`，此时黑方行棋。第 600 次模拟开始前根访问总数 599，根价值均为 0.093225725。两条候选边均已访问，按[选边公式](../../../src/mcts/search_tree.cpp)独立复算 `Q + sqrt(599) × (1.25 + ln(1 + 600/19652)) × P / (1+N)`，P 为加噪并归一后的实际先验。下表保留足以区分选边的位数。

| 边 | N | P | A 的 Q | 完整前缀的 Q | A 的分数 | 完整前缀的分数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D6 | 16 | 0.01624605014 | 0.07905088319 | 0.07905088412 | 0.108990587364 | 0.108990588295 |
| C8 | 10 | 0.01296945783 | 0.07205220461 | 0.07205221727 | 0.108990578527 | 0.108990591193 |

D6 减 C8 的选边分数在 A 中约为 +8.84×10⁻⁹，在完整前缀中约为 −2.90×10⁻⁹。两边先验和原有访问数相同，极小的平均价值差异改变了最后一次回传。该位置的策略目标确有差异，不能承诺两种模式逐访问相等。

这两次基准更新的双头有效数依次为 91 / 381、83 / 383。两种模式对应步的损失和梯度范数一致，更新后第 2 步模型段 SHA-256 均为 `58301ba7a282809b65af7ab1e94c9324d3f5d187d17e748c63beb6b681364c5d`。仅限此次抽样，不能保证后续训练轨迹重合。

### 检查搜索中的选边顺序

两组各再重放一次。读取短测归档的第 0 步纯权重，保留实验与快照身份校验，按各自的采集序号初始化相同的随机流。在独立诊断程序中同时推进完整前缀和 A，记录网络双头和 [PUCT 选边](../../../src/mcts/search_tree.cpp)。每种模式分别与关闭记录时的 64 盘数据库原文和补齐总数比对，全部吻合。诊断运行不参与计时。

同一轮中按盘槽、已实走序列和当前完整分支前缀对齐。仅对相同输入逐元素检查双头，标准仍为 `rtol=1e-4`、`atol=1e-5`。不同分支单列。在同盘同手、同一次回传、同一父路径的选边中，另数选中动作不同的次数。选边发生在树内，实走在整手搜索结束后才决定。

| 组 | 已对齐的预测行 | 分支不同的行 | logits 最大绝对误差 | 价值最大绝对误差 | 树内选边不同次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 633,744 | 41 | 4.17×10⁻⁷ | 1.42×10⁻⁷ | 41 |
| 2 | 581,826 | 10 | 3.58×10⁻⁷ | 1.34×10⁻⁷ | 10 |

两组对齐的 1,215,570 行均在容差内。另有 51 行同轮选择了不同的叶，未把不同输入的输出差计作误差。

**为什么第 1 组的临时历史多填了 22 组。** 从 0 起算的开局号 17 第 58 手，根的第 546 次选边时，A 中动作 48 领先动作 44 约 1.58×10⁻⁹，完整前缀中动作 44 领先约 1.95×10⁻⁹。第 547 次两边各选了另一个动作。两个叶 `[48,37]` 和 `[44,2,0]` 交换了计算顺序。次轮合批时，22 行中的最长前缀因此相差一手。

| 调度轮 | A 的行数 × 最大局部深度 − 有效深度之和 | 完整前缀同项 | 补齐差 |
| --- | --- | --- | ---: |
| 12,497 | 22 × 3 − 44 = 22 | 22 × 3 − 45 = 21 | +1 |
| 12,498 | 22 × 3 − 42 = 24 | 22 × 2 − 41 = 3 | +21 |

逐批复算，其余 6 轮补齐差之和为 0。两种模式的同组有效深度直方图、根访问记录与实走完全一致。第 2 组补齐总数相同，也出现过改变选边次序的情况。由此可见，只看整组计数或最终实走都无法核对每个叶的数值。

本机诊断脚本和原始记录位于 `tmp/latent-e80ade4/`，用 `trace_setup.py` 生成带只读记录的临时源码，`trace.cpp` 逐轮对照，`trace1.log`、`trace2.log` 保存分数和请求，`trace_compare.py` 验证开关记录前后的输出。正式引擎和测试不读取这些文件。

## 复现步骤

在仓库根目录执行。先用宿主机的 `python launch.py test` 构建并运行日常测试。满载测试需另行运行，要求有足够显存的 CUDA 设备。下面的命令在 `docker compose run --rm --no-deps -e OMP_NUM_THREADS=1 dev bash` 内执行。使用新的实验名和临时目录，保留现有实验及恢复点。

### 正式配置的短测副本

在仓库根目录先用宿主机执行以下命令，取出当时的正式模板，在 Docker 内继续运行后面的脚本。这样即使新实验的默认配置改变，也能用原有字段复现。

```powershell
python -c "import pathlib, subprocess; p=pathlib.Path('tmp/latent-check'); p.mkdir(parents=True); (p/'first_train.toml').write_bytes(subprocess.check_output(['git','show','6f72ea8:xiaqi/configs/first_train.toml']))"
```

脚本从该模板生成两份混合预算配置、四份固定预算配置及 32 个合法前缀。两个混合配置只在 `use_kv_cache` 上不同。固定预算的策略门槛由引擎另行推导，固定根探测不训练。

```bash
python - <<'PY'
from pathlib import Path
import json

p = Path("tmp/latent-check")
assert (p / "first_train.toml").is_file()
short = (p / "first_train.toml").read_text()
assert "use_kv_cache = true" in short
for old, new in [("batch_size = 4096", "batch_size = 64"),
                 ("min_train_windows = 16384", "min_train_windows = 64"),
                 ("min_games = 160", "min_games = 32"),
                 ("\nsteps = 6\n", "\nsteps = 2\n"),
                 ("games_per_task = 160", "games_per_task = 32"),
                 ("archive_interval_steps = 100", "archive_interval_steps = 2")]:
    assert old in short
    short = short.replace(old, new)
for mode in ("branch", "prefix"):
    text = short if mode == "branch" else short.replace("use_kv_cache = true", "use_kv_cache = false")
    (p / f"{mode}.toml").write_text(text)
    fixed = text.replace('budget_mode = "mixed"', 'budget_mode = "fixed"\nfixed_budget = 600')
    (p / f"600-{mode}.toml").write_text(fixed)
    profile = fixed.replace("[selfplay]\n", "[selfplay]\nprofile_search = true\n")
    (p / f"600-{mode}-profile.toml").write_text(profile)
roots = [[]] + [[(23*s + 17*i) % 81 for i in range(1 + s%8)] for s in range(1,32)]
(p / "roots.json").write_text(json.dumps(roots))
PY
```

### 满载与短周期

```bash
cmake --build build --parallel 2 --target latent_load_test
build/src/selfplay/latent_load_test "all 19232*"
build/src/selfplay/latent_load_test "replay identical*"

python -m xiaqi new latent-check-short --config tmp/latent-check/branch.toml --mode mixed --steps 1 --show-games 1
python -m xiaqi resume latent-check-short --mode mixed --steps 2 --show-games 1
python -m xiaqi doctor latent-check-short --verify
```

### 纯权重独立对局

以下示例直接从短测的归档事件选择权重。用[协议测试](../../../src/engine/protocol_test.py)另查训练和保存限制。

```bash
python - <<'PY'
import asyncio, json
from xiaqi.engine.client import open_engine, result
from xiaqi.experiment.files import locked_experiment, read_config
from xiaqi.engine.replay import replay

async def play(name):
    with locked_experiment(name) as exp:
        cfg = read_config(exp.root, new=False)
        events = [json.loads(s) for s in (exp.root/"events.jsonl").read_text().splitlines()]
        saved, = [e for e in events if e["kind"] == "archive" and e["model_step"] == 2]
        async with open_engine(exp.root, cfg.engine_settings, lambda *_: None, writer_fd=exp.writer_fd) as engine:
            loaded = result(await engine.request("load_checkpoint", path=saved["path"], mode="weights",
                                                 snapshot_id=saved["snapshot_id"]))
            assert loaded["model_step"] == 2 and loaded["model_version"] == saved["model_version"]
            status = result(await engine.request("status"))
            assert status["optimizer_location"] == "weights_only" and not status["pool_allocated"]
            rule = status["settings"]["by_size"]["9"]
            ids = [20, 60]
            while len(ids) < rule["max_moves"]:
                out = result(await engine.request("eval_move", board_size=9, prefix=ids, budget=4))
                ids.append(out["action"])
                if out["terminal"]:
                    break
            assert out["terminal"] and not result(await engine.request("save_and_quit"))["saved"]
        game = dict(game_id=1, model_step=2, board_size=9, komi=rule["komi"], ko_rule=rule["ko_rule"],
                    max_moves=rule["max_moves"], move_count=len(ids), black_result=out["black_result"],
                    end_reason="two_passes" if ids[-2:] == [81, 81] else "move_limit",
                    record_text="\n".join(map(str, ids)))
        frame, = replay([game])
        assert [m["id"] for m in frame["moves"]] == ids
        assert frame["black_result"] == out["black_result"] and frame["black_margin"] == out["black_margin"]
        print(loaded["path"], len(ids), frame["end_reason"], frame["black_margin"])

asyncio.run(play("latent-check-short"))
PY
```

### 固定局面和完整采棋

```bash
p=tmp/latent-check
for mode in branch prefix branch-profile prefix-profile
do
    n=3
    case $mode in *-profile) n=1 ;; esac
    python -m xiaqi.search_benchmark "latent-check-600-$mode" \
        --config "$p/600-$mode.toml" --prefixes "$p/roots.json" --repeats "$n"
done
for mode in branch prefix
do
    python -m xiaqi.benchmark "latent-check-games-$mode" --config "$p/$mode.toml" --groups 2 --updates 2
done
```

[计时与采棋统计](../../../xiaqi/README.md#采棋告警和计时)写入各自的 `runs/<实验名>/events.jsonl`。读 `probe`、`timed_games`、`collection` 和 `train_metrics` 时按实验、请求、模型版本分开。固定根检查 `probe_backups`，整盘按 `timed_games` 统计，同一请求的 `collection` 事件不要重复累加。另核对实走访问总数、`backup_depths`、`inference`、`forwards`、`batching`、`encoder_cache.fixed` 及释放后显存。整盘按采集序号和开局号配对，用 `committed.game_id` 取回各自的数据库棋谱。

本机原始记录保存在忽略目录。短测用 `latent-short-e80ade4`，固定局面用 `latent-{branch,prefix}[-profile]-600-e80ade4`，整盘用 `latent-games-{a,full}-e80ade4`。短测配置副本、旧基线日志和受控满载输出分别在 `tmp/latent-e80ade4/short.toml`、`baseline.log` 和 `saturation2.log`。仓库中的命令可生成新记录，随机权重、自博弈轨迹和设备耗时允许有差异。
