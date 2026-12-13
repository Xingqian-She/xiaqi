#pragma once

#include "go_env/go_action.h"
#include "mcts/score_utility.h"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace xiaqi {

struct SearchPrediction {
    std::array<float, kActionCount> priors{};  ///< 按 ActionId 排列的非负有限权重，至少一项为正。
    float value = 0;                          ///< 此节点执子方视角的胜负预测，有限且在 [-1,1] 内。
    float score_mean = 0;    ///< 此节点执子方终局净分差均值，有限目数。
    float score_stdev = 0;   ///< 分差标准差，非负有限目数。
};

struct TerminalScore {
    int value;      ///< 终局下一执子方胜负 -1/0/1，须与 margin 符号一致。
    double margin;  ///< 同一视角的实际净目数，含贴目。
};

struct SearchLimits {
    int budget = 0;     ///< 正整数，完成到根边的回传次数。
    int max_depth = 0;  ///< 0 表示不限深度；正数为整树上限。根深度为 0。

    double dynamic_score_utility_factor = kDefaultScoreFactor;  ///< [0,1]，零只优化胜负。

    /// 预算非正、深度为负或效用权重越界时抛 std::invalid_argument，可在发起根推理前校验。
    void validate() const;
    /// 每次回传至多增加一层。按实际预算给深度直方图预留空间。
    size_t depth_bins() const;
};

/// 按真实回传次数平均。根统计属于根方，边统计属于父方，未访问各项为零。
struct SearchAverages {
    double mean_value = 0;     ///< 纯胜负 [-1,1]。
    double mean_utility = 0;   ///< 逐叶综合效用的平均，绝对值不超过 1+分差权重。
    double score_mean = 0;     ///< 目。
    double score_mean_sq = 0;  ///< 二阶原点矩，目²。
    double score_stdev() const;  ///< 同时计入叶内方差和叶间差异的标准差，目。
};

struct SearchEdgeStats : SearchAverages {
    ActionId action;
    double prior;           ///< 选边用的先验 P，真实根混入噪声后为混合值。
    std::uint32_t visits;   ///< 此边已完成的模拟数 N。
};

/// 可选的真实根诊断，按动作 ID 取值，仅合法边有意义。未实际抽样时 noise 为空。
struct RootPolicy {
    std::array<double, kActionCount> model{};
    std::optional<std::array<double, kActionCount>> noise;
};

struct VisitedAction {
    SearchEdgeStats edge;  ///< 入边统计，mean_value 为根执子方视角。
    float child_value;      ///< 子节点最初的估值，视角为下一执子方。
    bool terminal;          ///< true 表示 child_value 来自棋规，未做模型推理。
};

/// 一次叶评估请求。持有从本手根出发的完整动作前缀，拷贝可跨队列共享只读内容。
using LeafRequest = std::shared_ptr<const std::vector<ActionId>>;

struct LeafNodes {
    std::vector<int64_t> ancestors;  ///< ROOT (0) 至父节点，每层一个已回填的树内编号。
    int64_t child;                   ///< 本次成功回填时分配的编号，仅在本手内有效。
};

/// 一手棋的 CPU 搜索树。每树至多一个在途请求，同一实例的读写由调用方串行组织。
class SearchTree {
public:
    /// 同步读取并复制根数据。合法动作集须非空、无重复且编号有效，接受任意顺序。
    /// 根先验在合法边上归一化，若正权重全在非法点上则合法边均分。所有边从 N=Q=0 开始。
    /// 无效动作集、预测或限制抛 std::invalid_argument。
    SearchTree(std::span<const ActionId> legal_actions, const SearchPrediction& root, SearchLimits limits);
    SearchTree(const SearchTree&) = delete;
    SearchTree& operator=(const SearchTree&) = delete;

    /// 从根按 PUCT 选路。遇到已评估的深度上限节点时直接回传并继续，预算完成时返回空指针。
    /// 否则返回一个新请求，等待 complete_leaf。有请求待回填时再次调用抛 std::logic_error。
    LeafRequest next_leaf();

    /// 取得当前请求的节点路径副本供合批评估使用，错树或过期请求抛 logic_error。
    LeafNodes pending_nodes(const LeafRequest& request) const;
    int budget() const { return limits_.budget; }

    /// 将本树当前请求及其预测回填一次，建立叶节点并逐层翻转价值、更新路径边的 N 和 Q。
    /// 错树、过期或空请求抛 std::logic_error。无效预测抛 std::invalid_argument，可用原请求重试。
    /// legal 是该非终局叶完整、非空的合法集，语义与根相同。以上错误均保留请求与统计。
    void complete_leaf(const LeafRequest& request, const SearchPrediction& prediction,
                       std::span<const ActionId> legal);
    /// 提交棋规面积计分终局，标准差为零。非法结果抛 invalid_argument 并保留请求。
    void complete_terminal(const LeafRequest& request, TerminalScore score);
    /// 根构造后、首次选边前至多调用一次。对合法先验混入 Dirichlet(total_concentration/n)。
    /// fraction 属于 [0,1]，总浓度有限且为正。零比例不消耗 rng。
    /// snapshot 非空时同步写入混合前合法先验和实际使用的归一化噪声，不额外抽样。
    void mix_root_noise(double fraction, double total_concentration, std::mt19937_64& rng,
                        RootPolicy* snapshot = nullptr);
    /// 复制已回传的真实根边和子节点初值。非法或未访问的动作抛 invalid_argument。
    VisitedAction visited_action(ActionId action) const;
    /// 按各边访问数加权的根方纯胜负均值，范围 [-1,1]。零访问抛 logic_error。
    double search_value() const { return search_stats().mean_value; }
    /// 已回传根边按访问数加权的独立快照，不包含根网络初值。零访问抛 logic_error。
    SearchAverages search_stats() const;
    /// 根模型初值和本手固定中心，均为根方视角。
    SearchAverages root_prediction() const { return nodes_.front().initial; }
    double center() const { return center_; }
    /// 每次回传的完整路径深度直方图，索引 0 为真实根。视图有效至树销毁。
    std::span<const int> backup_depths() const { return backup_depths_; }

    /// 根预测时执子方的原始胜负价值。
    float root_value() const { return nodes_.front().initial.mean_value; }
    /// 已回传到根边的模拟数，等于全部根边 visits 之和。
    int completed_simulations() const { return nodes_.front().visits; }
    /// 按动作编号升序返回全部合法根边的独立快照，含零访问边。
    std::vector<SearchEdgeStats> root_edges() const;

private:
    struct Edge {
        SearchEdgeStats stats;
        std::optional<std::size_t> child;
    };
    struct Node {
        SearchAverages initial;
        SearchAverages backed;
        int visits = 0;  // 从这个节点出发的各边访问数之和。
        std::vector<Edge> edges;
        bool terminal = false;
    };
    struct PathEdge {
        std::size_t parent;
        std::size_t edge;
    };

    Node make_node(const SearchPrediction&, const std::bitset<kActionCount>& candidates,
                       bool at_depth_limit) const;
    std::size_t select_edge(const Node& node) const;
    SearchAverages estimate(double value, double mean, double stdev) const;
    void backup(SearchAverages sample);
    void check_pending(const LeafRequest& request) const;
    void attach(Node node);

    SearchLimits limits_;
    double center_;
    double root_visited_mass_ = 0;
    std::vector<Node> nodes_;  // 子节点及路径都用下标，扩容后仍有效。
    std::vector<PathEdge> path_;
    LeafRequest pending_;
    bool mixed_noise_ = false;
    std::vector<int> backup_depths_;
};

}  // namespace xiaqi
