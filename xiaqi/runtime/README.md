# 从一次启动到下一步更新

要改“接下来做什么”，从 [`run_schedule`](scheduler.py) 进入。要判断“恢复还缺几盘”，看 [`locate`](position.py) 即可。训练的停机时钟独立放在 [budget.py](budget.py)。[运行参数](../README.md#采棋训练与混合运行) · [实验与恢复点](../experiment/README.md) · [引擎协议](../../src/engine/协议.md)

## 为什么达到最低盘数还要补一盘

执行 `python launch.py try plan`。在[计划示例](../plan_example.py)里，9 路最低采 3 盘，每批 2 盘。第一批已经完成，第二批分配了两个开局，只交付了一个。`2 × 2 − 1 = 3`，虽然下限已满足，已经分配的开局仍要逐个完成。把 `missing=[1]` 改成 `missing=[]`，下一项就变为 19 路。两种尺寸都够了，再联合训练一次，只记一个全局步。

- [`Plan.next_update`](../plan.py) 只从计划内累计步数确定下一次训练，以及它之前的连续采集阶段。`StageKey` 区分循环、阶段和该阶段的训练步。
- [`locate`](position.py) 再按权重版本和阶段键查询最后一批。[`Round`](../database/records.py) 记录目标盘数、批号与缺少的开局。已分配的补采批同样先补齐。生产调度和 `doctor --verify` 使用同一判断，查询不改状态。
- [`run_schedule`](scheduler.py) 分配新批或接续旧批。恢复时先按[回填规则](refill.py)从棋谱库重建各池。即使经验池已能抽样，已分配的计划任务仍有效。独立采棋只受本次预算约束。

[内存定位用例](position_test.py) · [跨进程与跨循环用例](scheduler_test.py) · [多池回填](refill_test.py)

## 谁能推进哪些状态

[`run_experiment`](lifecycle.py) 持有实验写锁，准备数据库、引擎与输出，负责最终保存和关闭。一次只有一个采棋或训练请求在执行。[`RunControl.execute`](control.py) 可在等待期间提交控制命令，等待最终回执。[`Budget`](budget.py) 记录本次步数或盘数、时限和首先触发的停止原因。

[`train_step`](train.py) 发送一步请求，用 [`training_result`](train.py) 核对最终回执及其指标。引擎失败、错步、缺失或重复的指标、缺口与请求不一致都会报错。停止请求有可能晚于引擎开始整步的时刻，须以真实结果为准。

| 结果 | 已发生的事实 | 调度 |
| --- | --- | --- |
| `Stopped` | 安全停止发生在开始前，步数未变，没有指标 | 进入收尾 |
| `NeedGames` | 没有更新，带按请求顺序排列的非空缺口 | 混合模式补第一个缺池，纯训练报告缺口。整批未产生起点且仍缺同池时报错 |
| `Updated` | 完整一步，收到对应的唯一指标及新权重版本 | 推进全局步和已见棋谱水位。正常计划更新推进计划步，跳过待采任务的额外训练保留计划步 |

[`Collector.collect`](collect.py) 为当前批申请持久采集序号。接收协程把完局放进队列，一个工作者按顺序调用 [`GameDelivery.receive`](delivery.py) 核验并逐盘提交。收到最终回执后还要排空队列、对账，随后调度器才能把新谱导入引擎。Ctrl+C 后保留已提交的完局，舍弃未完局。展示抽样、TensorBoard 和普通日志均不决定训练进度。

## 四个恢复检查

用隔离小实验，在新进程核对加载的快照身份、在线权重版本、`model_step`、`plan_steps`、`game_id` 与数据库实际提交。`game_id` 是训练已见的全库水位，库中可以有更新的棋谱。

| 停止点 | 重启核对 | 用例 |
| --- | --- | --- |
| 4 个开局已提交 2 盘 | 只补余下 2 盘，每个开局只提交一次 | [计时截断与交付](collection_test.py) |
| 第 3 步反向中收到停止 | 先完成、发布第 3 步，再从第 4 步继续。独立核对采样器、学习率和 AdamW 历史 | [前台中断](lifecycle_test.py) · [同批恢复](../../src/training/trainer_checkpoint_test.cpp) |
| 计划内两步只完成一步 | 只做剩余一步，再用更新后的权重采棋 | [跨循环调度](scheduler_test.py) |
| 完局已入库，完整快照未发布就异常退出 | 只认最新已发布快照，回填该盘，容许未保存的更新丢失。其他权重版本的棋谱不能抵扣本阶段配额 | [第 120 步恢复与第 121 步棋谱](collection_test.py) |

[回执反例](train_test.py) · [时钟和发布失败](budget_test.py) · [六尺寸闭环](board_size_test.py)。在开发容器的 `/workspace` 下用 `python -m unittest xiaqi.runtime.position_test xiaqi.runtime.train_test` 试纯判断。完整的跨进程用例按 [CTest 登记](../CMakeLists.txt) 执行。
