#include "mcts/search_tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace xiaqi {

void SearchLimits::validate() const {
    if (budget <= 0 || max_depth < 0) {
        throw std::invalid_argument("invalid budget or maximum depth");
    }
}

size_t SearchLimits::depth_bins() const {
    validate();
    return 1 + size_t(max_depth ? std::min(max_depth, budget) : budget);
}

SearchTree::SearchTree(BoardSize size, std::span<const ActionId> legal_actions, const SearchPrediction& root,
                       SearchLimits limits, MctsSelection selection)
    : size_(size), limits_(limits), selection_(selection) {
    if (selection != MctsSelection::Full && selection != MctsSelection::RankedRoot)
        throw std::invalid_argument("invalid MCTS selection");
    backup_depths_.resize(limits.depth_bins());
    // 每次回传最多新建一个节点。极大预算也不应在浅树第一次选边前分配整棵树。
    nodes_.reserve(1 + std::min(limits.budget,1024));
    nodes_.push_back(make_node(root, legal_actions, false));
}

void SearchTree::mix_root_noise(double fraction, double concentration, std::mt19937_64& rng,
                                RootPolicy* snapshot) {
    if (!(fraction >= 0 && fraction <= 1 && concentration > 0 && std::isfinite(concentration)))
        throw std::invalid_argument("invalid root noise parameters");
    if (mixed_noise_ || pending_ || completed_simulations()) throw std::logic_error("root noise already fixed");
    auto& edges = nodes_.front().edges;
    if (snapshot) {
        snapshot->model.assign(size_.action_count(), 0);
        snapshot->noise.reset();
        for (const auto& edge : edges) snapshot->model[edge.stats.action] = edge.stats.prior;
    }
    if (fraction > 0 && edges.size() > 1) {
        std::gamma_distribution<double> gamma(concentration / edges.size());
        std::vector<double> weights(edges.size());
        double sum = 0;
        for (auto& w : weights) { w = gamma(rng); sum += w; }
        // 极小浓度的 Gamma 样本可能全部下溢；对称极限均匀选一个尖峰。
        if (sum == 0) { weights[std::uniform_int_distribution<size_t>(0,edges.size()-1)(rng)] = 1; sum = 1; }
        if (snapshot) snapshot->noise.emplace(size_.action_count());
        for (size_t i = 0; i < edges.size(); ++i) {
            auto& p = edges[i].stats.prior;
            const double noise = weights[i]/sum;
            if (snapshot) (*snapshot->noise)[edges[i].stats.action] = noise;
            p = (1-fraction)*p + fraction*noise;
        }
    }
    mixed_noise_ = true;
}

VisitedAction SearchTree::visited_action(ActionId action) const {
    for (const auto& edge : nodes_.front().edges) {
        if (edge.stats.action == action && edge.child) {
            const auto& child = nodes_[edge.child];
            return {edge.stats, child.initial_value, child.terminal};
        }
    }
    throw std::invalid_argument("expected a visited root action");
}

double SearchTree::search_value() const {
    if (!completed_simulations()) throw std::logic_error("root has no backed-up value");
    return root_mean_;
}

SearchTree::Node SearchTree::make_node(const SearchPrediction& prediction, std::span<const ActionId> legal,
                                       bool at_depth_limit) const {
    if (prediction.priors.size() != size_t(size_.action_count()))
        throw std::invalid_argument("prior width does not match board_size");
    if (legal.empty()) throw std::invalid_argument("nonterminal node requires legal actions");
    std::array<bool,BoardSize(kBoardSides.back()).action_count()> candidates{};
    for (auto a : legal) {
        if (!size_.valid_action(a) || candidates[a]) throw std::invalid_argument("invalid or duplicate legal action");
        candidates[a] = true;
    }
    if (!std::isfinite(prediction.value) || std::abs(prediction.value) > 1) {
        throw std::invalid_argument("search value must be finite and in [-1,1]");
    }
    bool has_positive_prior = false;
    double candidate_mass = 0;
    for (ActionId action = 0; action < size_.action_count(); ++action) {
        const float weight = prediction.priors[action];
        if (!std::isfinite(weight) || weight < 0) {
            throw std::invalid_argument("search prior must be finite and nonnegative");
        }
        has_positive_prior = has_positive_prior || weight > 0;
        if (candidates[action]) {
            candidate_mass += weight;
        }
    }
    if (!has_positive_prior) {
        throw std::invalid_argument("search priors require a positive weight");
    }

    Node node{.initial_value = prediction.value};
    if (at_depth_limit) {
        return node;
    }
    const auto count = legal.size();
    node.edges.reserve(count);
    for (ActionId action = 0; action < size_.action_count(); ++action) {
        if (candidates[action]) {
            const double prior = candidate_mass > 0 ? prediction.priors[action] / candidate_mass : 1.0 / count;
            node.edges.push_back({{action, prior, 0}});
        }
    }
    return node;
}

void SearchTree::rank_root() {
    std::ranges::sort(nodes_.front().edges,[](const SearchEdgeStats& a, const SearchEdgeStats& b) {
        return a.prior == b.prior ? a.action < b.action : a.prior > b.prior;
    }, &Edge::stats);
}

std::size_t SearchTree::select_edge(const Node& node) const {
    constexpr double c_init = 1.25;
    constexpr double c_base = 19652;
    const double exploration = std::sqrt(node.visits) * (c_init + std::log1p((node.visits + 1.0) / c_base));
    // 真实根按访问过的先验质量估计未访问价值。内部节点保持零初值，避免早期偏置逐层放大。
    double fpu = 0;
    auto count = node.edges.size();
    if (&node == &nodes_.front()) {
        const double mass = std::clamp(root_visited_mass_, 0., 1.);
        fpu = std::lerp(double(node.initial_value), root_mean_, mass * mass);
        // 未访问边共用 FPU 和非负探索系数。首次访问总是选中先验最高的未访问边，
        // 因此已访问边始终是前缀，即使探索系数为零或舍入后同分也成立。
        if (selection_ == MctsSelection::RankedRoot) count = std::min(count,visited_root_edges_+1);
    }
    double best_score = -std::numeric_limits<double>::infinity();
    std::size_t best = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& edge = node.edges[i].stats;
        const double score = (edge.visits ? edge.mean_value : fpu) + exploration * edge.prior / (1.0 + edge.visits);
        const auto& old = node.edges[best].stats;
        if (score > best_score || (score == best_score &&
            (edge.prior > old.prior || (edge.prior == old.prior && edge.action < old.action)))) {
            best = i;
            best_score = score;
        }
    }
    return best;
}

LeafRequest SearchTree::next_leaf() {
    if (pending_) {
        throw std::logic_error("complete the pending leaf before selecting another");
    }
    if (selection_ == MctsSelection::RankedRoot && !completed_simulations()) rank_root();
    while (completed_simulations() < limits_.budget) {
        path_.clear();
        std::size_t node = 0;
        while (!nodes_[node].edges.empty()) {
            const auto selected = select_edge(nodes_[node]);
            path_.push_back({node, selected});
            const auto child = nodes_[node].edges[selected].child;
            if (!child) {
                std::vector<ActionId> prefix;
                prefix.reserve(path_.size());
                for (const auto& step : path_) {
                    prefix.push_back(nodes_[step.parent].edges[step.edge].stats.action);
                }
                pending_ = std::make_shared<const std::vector<ActionId>>(std::move(prefix));
                return pending_;
            }
            node = child;
        }
        backup(nodes_[node].initial_value);
    }
    return {};
}

LeafNodes SearchTree::pending_nodes(const LeafRequest& request) const {
    check_pending(request);
    LeafNodes result{.child = static_cast<int64_t>(nodes_.size())};
    result.ancestors.reserve(path_.size());
    for (const auto& edge : path_) result.ancestors.push_back(static_cast<int64_t>(edge.parent));
    return result;
}

void SearchTree::check_pending(const LeafRequest& request) const {
    if (!pending_ || request != pending_) {
        throw std::logic_error("leaf request does not match this tree's pending request");
    }
}

void SearchTree::complete_leaf(const LeafRequest& request, const SearchPrediction& prediction,
                               std::span<const ActionId> legal) {
    check_pending(request);
    attach(make_node(prediction, legal, path_.size() == size_t(limits_.max_depth)));
}

void SearchTree::complete_terminal(const LeafRequest& request, int value) {
    check_pending(request);
    if (value < -1 || value > 1) throw std::invalid_argument("terminal value must be -1, 0 or 1");
    attach(Node{.initial_value = static_cast<float>(value), .terminal = true});
}

void SearchTree::attach(Node node) {
    const auto value = node.initial_value;
    const auto child = nodes_.size();
    nodes_.push_back(std::move(node));
    const auto step = path_.back();
    nodes_[step.parent].edges[step.edge].child = child;
    backup(value);
    pending_.reset();
}

void SearchTree::backup(double value) {
    ++backup_depths_[path_.size()];
    for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
        value = -value;  // 从子节点执子方换到父方，跨段时同样翻转。
        auto& parent = nodes_[it->parent];
        auto& edge = parent.edges[it->edge].stats;
        ++parent.visits;
        if (it->parent == 0 && !edge.visits) {
            root_visited_mass_ += edge.prior;
            ++visited_root_edges_;
        }
        ++edge.visits;
        edge.mean_value += (value - edge.mean_value) / edge.visits;
    }
    root_mean_ += (value - root_mean_) / completed_simulations();
}

std::vector<SearchEdgeStats> SearchTree::root_edges() const {
    std::vector<SearchEdgeStats> result;
    result.reserve(nodes_.front().edges.size());
    for (const auto& edge : nodes_.front().edges) {
        result.push_back(edge.stats);
    }
    // 温度抽样和棋谱都按原始动作顺序读快照。
    if (selection_ == MctsSelection::RankedRoot) std::ranges::sort(result,{},&SearchEdgeStats::action);
    return result;
}

}  // namespace xiaqi
