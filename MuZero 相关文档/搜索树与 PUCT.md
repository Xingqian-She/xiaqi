# MuZero 搜索树、PUCT 与换根

## 首版方案

- 训练只用策略损失和价值损失，按实走步数对齐各深度的棋谱目标。 [开发规划的训练展开](开发规划.md#训练展开)
- 棋规只在真实根筛选合法动作，想象节点使用完整动作空间。
- 每手从真实局面重新编码并新建搜索树，访问次数和平均回报从零初始化。 [开发规划的搜索推理](开发规划.md#搜索推理)

## 同一个局面，两条推理路径

设 $o_t$ 是当前观测，包含输入需要的棋盘历史，$a$ 是黑棋实际要下的 E5。用 $g_s$ 表示原版 MuZero 的 Dynamics 中输出隐状态的部分，则两条路径分别得到

$$
\hat{s}_{t+1}=g_s(h(o_t),a),\qquad s_{t+1}=h(o_{t+1}).
$$

$o_{t+1}$ 来自棋规执行 E5 后的真实局面，此时轮到白棋。原版的训练目标约束策略、价值和奖励，允许 $\hat{s}_{t+1}$ 与 $s_{t+1}$ 不同。即便两条路径对当前局面的价值估计接近，继续推演白棋 F5 也可能得出不同结果。 [MuZero 原论文图 1](https://arxiv.org/pdf/1911.08265#page=3) · [Visualizing MuZero Models §4](https://arxiv.org/html/2102.12924#S4)

在[开发规划](开发规划.md)的 Transformer 方案中，用 $H_t$ 和 $H_{t+1}$ 分别表示实走 E5 前后的 Encoder 根记忆。对同一局面的计算可以并排看。

| 对应局面 | 上一棵树，黑棋落子前为根 | 新的一棵树，白棋落子前为根 |
| --- | --- | --- |
| 黑 E5 之后 | `Dynamics([E5], H_t)` 先得到 `s_1`，`Prediction([ROOT, s_1], H_t)` 读取深度 1 | `Prediction([ROOT], H_{t+1})` 读取深度 0 |
| 黑 E5、白 F5 之后 | `Dynamics([E5, F5], H_t)` 读取深度 2 | `Dynamics([F5], H_{t+1})` 读取深度 1 |

两个 Decoder 都会通过交叉注意力读取根记忆。换根后，根记忆和 Decoder 的输入前缀都变了。旧的 `s_1` 是一个动作位置的隐状态 token，新根的 `H_{t+1}` 则是 Encoder 输出的 82 个 token。即使两个节点的策略和价值恰好接近，也不能据此沿用旧树的后续隐状态、预测或 KV Cache。

## PUCT 怎么选动作

对树中节点 $s$ 的每条候选动作边 $a$，记录三个量。

| 记号 | 含义 |
| --- | --- |
| $P(s,a)$ | Prediction 给动作 $a$ 的策略先验。真实根按棋规屏蔽非法动作，在合法动作上归一化。 |
| $N(s,a)$ | 从节点 $s$ 出发，经过动作 $a$ 的模拟次数。令 $N_s=\sum_b N(s,b)$。 |
| $Q(s,a)$ | 经过这条边的模拟回报均值，本文统一记为父节点执子方的视角。 |

每次模拟从根出发，在遇到的每个已展开节点上选 PUCT 分数最高的动作。MuZero 附录 B 的选择式可写成

$$
\operatorname{PUCT}(s,a)=\widetilde Q(s,a)
+ P(s,a)\,\frac{\sqrt{N_s}}{1+N(s,a)}
\left[c_{\mathrm{init}}+\ln\!\left(\frac{N_s+c_{\mathrm{base}}+1}{c_{\mathrm{base}}}\right)\right].
$$

左项代表已搜到的价值，右项是探索加分。在同一个已走过的节点上，较高的 $P$ 或较低的 $N(s,a)$ 都会增加探索加分。原论文用 $c_{\mathrm{init}}=1.25$、$c_{\mathrm{base}}=19652$，还给出了对 $Q$ 的归一化 $\widetilde Q=(Q-Q_{\min})/(Q_{\max}-Q_{\min})$，其中最值取自当前的树。当范围为零时可以直接用 $Q$。下面用围棋的有界价值演示，取 $\widetilde Q=Q$。 [MuZero 原论文附录 B 式 (2)、(5)](https://arxiv.org/pdf/1911.08265#page=12)

假设某节点只有 A、B 两个候选动作，总共走过 9 次。此时方括号约为 $1.251$。

| 动作 | $P$ | $N$ | $Q$ | 探索加分 | PUCT 分数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.60 | 8 | 0.30 | 0.25 | 0.55 |
| B | 0.40 | 1 | 0.10 | 0.75 | 0.85 |

下一次模拟选 B，因为它只搜过一次，探索加分足以超过 A 的价值优势。首次从新节点往下选时，若所有边的 $N$ 和初始 $Q$ 都为零，可用最大的 $P$ 打破平局。 [MiniZero 的 PUCT 选择代码](../third_party/minizero/minizero/actor/mcts.cpp)

### 展开、回传与实走

一次模拟沿 PUCT 选出的路径走到尚未展开的边，Dynamics 推演一步，Prediction 给出新节点的策略 $p$ 和价值 $v$。用 $p$ 初始化新节点出边的先验，把 $v$ 沿本次路径回传。 [MuZero 原论文附录 B](https://arxiv.org/pdf/1911.08265#page=12)

围棋可以用无中间奖励、折扣 $\gamma=1$ 的设定。若价值头用 $[-1,1]$ 表示当前执子方的胜负值，每往父节点回传一层就翻一次符号。例如白棋执子的叶节点得到 $+0.6$，通往它的黑棋动作收到 $-0.6$。令 $u$ 是已转换到父节点视角的这一次回报，则沿路径逐边更新

$$
N'=N+1,\qquad Q'=Q+\frac{u-Q}{N'}.
$$

搜索结束后，实际下哪一手由根边访问次数决定，例如选 $N$ 最大的着法，或按带温度的 $N^{1/\tau}$ 分布采样。按当前棋谱规划，保存根边访问次数，训练时归一化为策略目标 $\pi(a)=N(s_{\mathrm{root}},a)/\sum_b N(s_{\mathrm{root}},b)$。$P$ 引导搜索，$\pi$ 记录搜索怎样分配了预算。 [MuZero 原论文附录 D](https://arxiv.org/pdf/1911.08265#page=13) · [开发规划](开发规划.md#棋谱存储与经验回放)

### 想象节点的合法动作

原版 MuZero 只在真实根用棋规屏蔽非法动作。想象中黑棋下 E5 后，白棋节点的动作空间仍包含 E5，PUCT 有可能搜到这个非法应手，并将估值回传。这个分支会影响真实根对黑棋着法的判断，实走时仍只从根的合法边中选动作。训练时，真实局面的搜索目标给非法动作分配零访问量。若策略损失在全动作空间上做 softmax，这会压低非法动作的先验，但搜索仍可能选到它们。 [MuZero 附录 A](https://arxiv.org/pdf/1911.08265#page=11) · [MiniZero 的 MuZero 候选动作生成](../third_party/minizero/minizero/actor/zero_actor.cpp#L233)

## 已有实现怎么处理换根

- **MuZero 和 MiniZero 的做法**。原论文在每个真实时间步用观测初始化根，再做 MCTS。仓库里的 MiniZero 在真实落子后重置搜索，清空树中保存的隐状态和价值范围，下一次根推理读新局面的特征。 [MuZero 图 1 与附录 A](https://arxiv.org/html/1911.08265) · [MiniZero 落子后重置](../third_party/minizero/minizero/actor/actor_group.cpp) · [根推理](../third_party/minizero/minizero/actor/zero_actor.cpp) · [树重置](../third_party/minizero/minizero/actor/mcts.cpp)
- **使用真实规则模拟的 AlphaGo Zero**。论文明确把实际落子对应的子节点提升为新根，并保留子树及其统计。树内本来就是按真实棋规走到的局面。围棋实现复用时要匹配完整的局面状态，包括执子方、规则所需历史，以及网络输入所需历史。 [AlphaGo Zero 论文 Methods 的 Search 小节](https://gwern.net/doc/reinforcement-learning/model/alphago/2017-silver.pdf#page=8)
- **ReZero 在重分析中复用估值**。它在回放数据的重分析中沿棋谱倒序搜索，用后一个局面的根价值帮助评估前一个局面的对应子节点。 [ReZero §4.1](https://arxiv.org/pdf/2404.16364#page=4)

## EfficientZero 的一致性损失

EfficientZero 的表征输出和 Dynamics 输出能送入同一个投影器，再在投影空间比较。本方案的 `H_{t+1}` 有 82 个 token，`s_1` 只有一个 token，无法直接逐 token 对齐，也不能照搬它的共享投影器接法。 [EfficientZero §4.1](https://arxiv.org/pdf/2111.00210#page=5) · [官方训练代码](https://github.com/YeWR/EfficientZero/blob/main/core/train.py#L135-L140)

在首版训练中，同一个真实局面既可能作为根被编码，也可能作为较早根的推演目标。两种路径在被采到时分别学习该局面的策略和价值标签。 [开发规划的训练展开](开发规划.md#训练展开)

## 同一棵树内的缓存

缓存复用的评估范围是同一根下的搜索分支。两路 Decoder 的交叉注意力 K/V 可以各自按层投影一次，供各分支使用。两条分支共享同一前缀时，还可以共享该前缀的因果自注意力 KV Cache，分叉后分别追加。用同一根和同一动作序列对照逐步推理与整段前向，核对隐状态、策略和价值。 [开发规划的搜索推理](开发规划.md#搜索推理)
