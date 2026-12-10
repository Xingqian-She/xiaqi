# C++ 引擎与调度

首版设计由同一 Linux 容器内的 Python 调度器驱动常驻 C++ 引擎。一次命令可以要求下 32 盘棋或训练 100 步。完成后引擎交付结果，等待 Python 选择下一项任务。已交付的数据模块和代表性测试见[模块索引](模块索引.md)。

## 进程职责

| 组件 | 职责 |
| --- | --- |
| C++ 引擎 | 通过本机管道从 `stdin` 接收 JSONL 命令，向 `stdout` 交付事件与回执，读写本地检查点。持有在线模型、优化器和内存经验池，执行棋规、观测、MCTS、推理合批与 KV Cache、棋谱编解码与复盘、采样和训练。 |
| Python 调度器 | 管理实验目录，启动引擎，根据命令回执安排任务和保存。通过本地数据库连接读写棋谱，负责浏览器连接、日志和前台退出。后续跨机分发权重和传输棋谱也由 Python 负责。 |
| PostgreSQL | 管理本实验的数据库文件，执行 Python 提交的 SQL，为棋谱分配 `game_id` 并提交事务。 |
| 浏览器界面 | 通过 Python 选择和查看当前自对弈棋局，显示搜索统计与训练曲线。 [观战与训练日志](<观战与训练日志.md>) |

## 实验目录与启动

在开发容器内用 `python -m xiaqi new <实验名>` 或 `python -m xiaqi resume <实验名> [--checkpoint <本地路径>]` 启动。首训配置默认混合运行，小配置和旧实验默认只训练。两条命令均支持 `--mode collect|train|mixed`，只采集用 `--games N` 指定本次完局数，只训练或混合用 `--steps N` 指定本次新增完整更新数。实验名定位 `runs/<实验名>/`，Python 取得独占写权限后再选检查点和启动数据库。[可运行的小模型示例](../xiaqi/README.md)

```text
runs/go-9x9/
  config.toml
  checkpoints/step-000120.pt
  postgresql/
  events.jsonl
  tensorboard/                 # 观战阶段的指标导出目录
```

| 启动方式 | Python 打开该实验后的动作 |
| --- | --- |
| `new go-9x9` | 已有检查点时停止新建并提示使用 `resume`。在新目录写入本次选用的配置，也可以使用预先准备的 `config.toml`。用 PostgreSQL 工具在空的 `postgresql/` 下初始化并建表，已有本实验棋谱库时打开原库。让 C++ 随机初始化模型并执行 `save()`，写成 `checkpoints/step-000000.pt` 后才开始采棋或训练。 |
| `resume go-9x9` | 读取原配置，打开原数据库，只在本实验的 `checkpoints/` 中比较形如 `step-<数字>.pt` 的正式文件，选**数字步数最大**的一份。Python 发 `load_checkpoint(path=选定文件, mode="resume")`，核对回执步数与文件名，再从原库回填。 |
| `resume go-9x9 --checkpoint checkpoints/step-000120.pt` | 显式选择本地文件。相对路径以实验根目录为基准，解析后须属于该实验的 `checkpoints/`。若已有第 240 步，停止这次启动并提示最新步数。要从第 120 步另行训练，将这份完整检查点放入独立实验目录，在那里准备配置和所需的独立棋谱库后续训。 |

启动入口按所选 `postgresql/` 启动本地 PostgreSQL，Python 通过该实例的本机连接访问 `games`。续训遇到缺库、缺检查点、文件校验失败或步数不符时，报告具体目录或文件并停止启动。正常结束后关闭连接和数据库，以后查棋谱可以单独启动同一实验的库。这沿用了 AlphaZero 按实验名选库和选最新步数的用法。[旧版启动器](https://github.com/Xingqian-She/xiaqi/blob/71a7b5358392f43550ca96cffddba3dddfc60730/scripts/run.ps1#L19-L61) · [旧版选档](https://github.com/Xingqian-She/xiaqi/blob/71a7b5358392f43550ca96cffddba3dddfc60730/src/control/training_controller/training_controller.py#L429-L435)

## 自对弈和训练

Python 将实验根目录和引擎所需的配置传给 C++。引擎校验配置，按需创建优化器和经验池。采集端可以只读本地权重，训练端可以导入库中已有的棋谱。

同一 LibTorch 模型提供整段训练前向、真实根推理和叶子推理。一次 `selfplay` 在评估模式和 `InferenceMode` 下使用同一版权重，每盘记录实际使用的 `model_step`。一次 `train(steps=S)` 要求完成 `S` 次优化器更新，每步各抽一个完整 batch。混合运行直接用更新后的内存权重采集。C++ 在训练转采集时自动将优化器状态暂存到主存，下次训练自动恢复。[完整训练更新](开发规划.md#完整训练更新)

每盘各自拥有真实环境和当前搜索树。首版从每棵树取至多一个待评估叶子，跨多盘组成 GPU 批次。根观测和叶子请求分别合批，按请求将策略和价值回写到所属搜索树。每手分配新的根状态，按 [搜索树与 PUCT](<搜索树与 PUCT.md#同一棵树内的缓存>) 管理分支缓存。

## 运行命令

下面三段分别展示一次独立启动。每行用 `命令(参数)` 简记 Python 发给本次引擎的 JSONL 请求。Python 在任务执行中持续接收事件，收到最终回执后再发下一行。[引擎命令协议与 JSONL 实例](引擎命令协议.md#消息与执行顺序)

只训练和混合运行共用配置中的例行保存间隔，以全局 `model_step` 达到间隔的倍数为准。一次任务若跨过保存步，Python 将请求的更新数分段，在该步收到训练回执后发 `save()`。

### 只采集

只采集也按实验名打开棋谱库，Python 直接让 C++ 只读第 120 步检查点的推理权重。收到一盘完整棋谱就提交 PostgreSQL。两批棋都使用第 120 步的权重，整个过程只需推理资源。

```text
load_checkpoint(path="checkpoints/step-000120.pt", mode="weights")
selfplay(games=32)
selfplay(games=32)
save_and_quit()
```

### 只训练

从同一实验的完整检查点续训。Python 从最新已提交的棋谱开始分页回填，每页执行一次 `add_games`。`committed_page` 是一页带数据库 `game_id` 的记录。达到回填目标或读完棋谱后，核对逐盘回执和开训条件。若仍不足，报告现有起点数和距开训所缺的数量。[数据库回填](棋谱数据库.md#写入与经验回放) · [开训条件](引擎命令协议.md#train)

下例从 120 步开始，池已达标，本实验设为每 60 步保存一次。先训练到 180 步并保存，再训练到 220 步，正常退出时补存。两段合计更新 100 步，按首训批量共抽取 409,600 个窗口。

```text
load_checkpoint(path="checkpoints/step-000120.pt", mode="resume")
add_games(games=committed_page)
train(steps=60)
save()
train(steps=40)
save_and_quit()
```

### 同机采集和训练

单机 Python 调度器的一个**调度轮**包括一次采集、逐盘提交数据库、导入已提交棋谱，以及达标后完成本轮训练更新。局数和更新数由 Python 按实验配置指定。正式训练前用同一模型、正式有效批量和采棋并发数短测，按每轮局数和步数折算耗时，再选固定或混合预算。[首训实验配置](开发规划.md#首训实验配置) · [短程计时与选择条件](施工顺序.md#6-自对弈训练闭环)

按首训取值，一轮采 160 局，新增起点数为这些棋局的实走手数之和。每个达标轮更新 6 步，共抽取 `6 × 4096 = 24,576` 个窗口，跨步重复的起点按抽到的次数计。每步含 `4096 / 32 = 128` 个 mini-batch。在 `K=5` 时，全轮最多有 `24,576 × 6 = 147,456` 个待预测位置，三个头各自的有效标签数由掩码决定。

Python 在采集最终回执后发 `add_games`，核对逐盘结果及池状态。按首训门槛，少于 16,384 个可采样起点时本轮更新 0 步，继续采集或从已提交棋谱回填。即使恰好够抽一个完整 batch，也要等池达到开训门槛。某轮入库或复盘失败时，Python 记录相应对局并暂停该轮训练。旧版 AlphaZero 的 `min_new_games_before_train` 按新增且有样本的棋局计数，本版开训依据是窗口起点。[采样与整盘淘汰](../src/replay_buffer/README.md) · [训练入口](引擎命令协议.md#train) · [旧版调度](https://github.com/Xingqian-She/xiaqi/blob/71a7b5358392f43550ca96cffddba3dddfc60730/src/control/training_controller/training_controller.py#L263-L275)

下例从新建实验开始，第一条 `save()` 写出 `checkpoints/step-000000.pt`。假设首批已满足开训条件，两轮都在下一个例行保存步之前。`first_games` 和 `next_games` 是两批已提交并带有 `game_id` 的整盘记录，第二批采棋使用第 6 步的权重。

```text
save()
selfplay(games=160)
add_games(games=first_games)
train(steps=6)
selfplay(games=160)
add_games(games=next_games)
train(steps=6)
save_and_quit()
```

需要连同优化器占用的主存一起释放时，可发 `unload_optimizer(target="disk")`。C++ 保存后释放，下次 `train` 自行恢复。`unload_replay_buffer()` 则只释放经验池，随后可以用已提交的棋谱回填。[资源释放命令](引擎命令协议.md#资源释放)

### 多机扩展位置

首版使用本地管道和检查点文件。以后接入另一台采集机时，它的 Python 可以取得同一实验的模型权重，将本机 C++ 交付的完整棋谱发给接收端。接收端提交后仍走 `add_games`。跨机连接、权重分发和上传重试留到多机版本。届时可在上传时携带重发沿用的来源标识，由接收端映射到持久的 `game_id`。

## 中断与保存

| 场景 | 调度器与引擎的行为 |
| --- | --- |
| 正常保存 | Python 发 `save`。C++ 在完整优化器步或推理批次之间保存，返回实际路径和步数，继续当前任务。 |
| 主动退出 | Python 发 `save_and_quit`。C++ 完成已开始的优化器步或当前推理批次，交付已完局，舍弃未完局，回报任务实际完成量。尚有未保存更新时补存，再回报退出结果。 |
| 第一次前台 Ctrl+C | Python 停止派发业务，走同一条主动退出流程。Linux 容器可用 `start_new_session=True` 让前台信号由 Python 接收。Python 持续读管道，逐盘提交，收到退出成功回执后关闭命令写端、排空输出并等待子进程。核对入库结果和日志后再关库。 |
| 意外中断 | 进程崩溃、引擎被单独强停或直接收到 Ctrl+C、命令管道提前断开时，未保存的更新、未提交的棋谱和在途任务均可舍弃。重启从写成的完整检查点和数据库中实际已提交的棋谱继续。 |

引擎保存失败时，Python 报告原因及本进程最近成功写入的检查点。若续训后尚无写入，向用户指出启动时加载的完整恢复点。命令通道仍开放时可以重试。数据库提交失败或结果待核实时，单独记录相应对局，即使引擎已成功退出也要向用户报告。[停止点、事件与退出回执](引擎命令协议.md#save_and_quit) · [棋谱提交边界](棋谱数据库.md#写入与经验回放) · [Python 子进程接口](https://docs.python.org/3/library/subprocess.html#subprocess.Popen)

## 人机对弈

同一可执行程序提供独立的 GTP 模式，启动时从指定检查点只读推理权重。用户或前端通过 `play`、`genmove`、`showboard`、`final_score` 和 `quit` 与引擎交互。该模式使用相同的围棋环境、模型和搜索，按人机对局设置搜索预算。先从终端完成一局人机对弈，核对实走、停一手和终局计分。[MiniZero 参考代码](../third_party/README.md)
