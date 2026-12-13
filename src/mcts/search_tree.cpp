#include "mcts/search_tree.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace xiaqi {
namespace {
std::bitset<kActionCount> legal_mask(std::span<const ActionId> actions) {
    if (actions.empty()) throw std::invalid_argument("nonterminal node requires legal actions");
    std::bitset<kActionCount> mask;
    for (int a : actions) {
        if (a < 0 || a >= kActionCount || mask[a]) throw std::invalid_argument("invalid or duplicate legal action");
        mask.set(a);
    }
    return mask;
}
}  // namespace

void SearchLimits::validate() const {
    if (budget <= 0 || max_depth < 0 || !(dynamic_score_utility_factor >= 0 && dynamic_score_utility_factor <= 1)) {
        throw std::invalid_argument("invalid budget, maximum depth or score weight");
    }
}

size_t SearchLimits::depth_bins() const {
    validate();
    return 1 + size_t(max_depth ? std::min(max_depth, budget) : budget);
}

SearchTree::SearchTree(std::span<const ActionId> legal_actions, const SearchPrediction& root, SearchLimits limits)
    : limits_(limits), center_(score_center(root.score_mean,kBoardSize)) {
    backup_depths_.resize(limits.depth_bins());
    nodes_.push_back(make_node(root, legal_mask(legal_actions), false));
}

void SearchTree::mix_root_noise(double fraction, double concentration, std::mt19937_64& rng,
                                RootPolicy* snapshot) {
    if (!(fraction >= 0 && fraction <= 1 && concentration > 0 && std::isfinite(concentration)))
        throw std::invalid_argument("invalid root noise parameters");
    if (mixed_noise_ || pending_ || completed_simulations()) throw std::logic_error("root noise already fixed");
    auto& edges = nodes_.front().edges;
    if (snapshot) {
        *snapshot = {};
        for (const auto& edge : edges) snapshot->model[edge.stats.action] = edge.stats.prior;
    }
    if (fraction > 0 && edges.size() > 1) {
        std::gamma_distribution<double> gamma(concentration / edges.size());
        std::vector<double> weights(edges.size());
        double sum = 0;
        for (auto& w : weights) { w = gamma(rng); sum += w; }
        // 极小浓度的 Gamma 样本可能全部下溢；对称极限均匀选一个尖峰。
        if (sum == 0) { weights[std::uniform_int_distribution<size_t>(0,edges.size()-1)(rng)] = 1; sum = 1; }
        if (snapshot) snapshot->noise.emplace();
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
            const auto& child = nodes_[*edge.child];
            return {edge.stats, float(child.initial.mean_value), child.terminal};
        }
    }
    throw std::invalid_argument("expected a visited root action");
}

double SearchAverages::score_stdev() const {
    return std::sqrt(std::max(0.,score_mean_sq-score_mean*score_mean));
}

SearchAverages SearchTree::search_stats() const {
    if (!completed_simulations()) throw std::logic_error("root has no backed-up value");
    return nodes_.front().backed;
}

SearchAverages SearchTree::estimate(double value, double mean, double stdev) const {
    // path_ 始终从真实根开始，重编码不会改变中心或走子奇偶。
    const double c = path_.size()%2 ? -center_ : center_;
    const double g = expected_score_utility(mean,stdev,c,kBoardSize);
    const double m2 = mean*mean + stdev*stdev;
    if (!std::isfinite(m2)) throw std::invalid_argument("score second moment overflow");
    return {value,value + limits_.dynamic_score_utility_factor*g,mean,m2};
}

SearchTree::Node SearchTree::make_node(const SearchPrediction& prediction, const std::bitset<kActionCount>& candidates,
                                       bool at_depth_limit) const {
    if (!std::isfinite(prediction.value) || std::abs(prediction.value) > 1) {
        throw std::invalid_argument("search value must be finite and in [-1,1]");
    }
    bool has_positive_prior = false;
    double candidate_mass = 0;
    for (ActionId action = 0; action < kActionCount; ++action) {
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

    Node node{.initial = estimate(prediction.value,prediction.score_mean,prediction.score_stdev)};
    if (at_depth_limit) {
        return node;
    }
    const auto count = candidates.count();
    node.edges.reserve(count);
    for (ActionId action = 0; action < kActionCount; ++action) {
        if (candidates[action]) {
            const double prior = candidate_mass > 0 ? prediction.priors[action] / candidate_mass : 1.0 / count;
            node.edges.push_back({{{},action,prior,0},std::nullopt});
        }
    }
    return node;
}

std::size_t SearchTree::select_edge(const Node& node) const {
    constexpr double c_init = 1.25;
    constexpr double c_base = 19652;
    const double exploration = std::sqrt(node.visits) * (c_init + std::log1p((node.visits + 1.0) / c_base));
    // 真实根按访问过的先验质量估计未访问价值。内部节点保持零初值，避免早期偏置逐层放大。
    const double m = std::clamp(root_visited_mass_,0.,1.);
    const double fpu = &node == &nodes_.front() ? std::lerp(node.initial.mean_utility,node.backed.mean_utility,m*m) : 0.;
    double best_score = -std::numeric_limits<double>::infinity();
    std::size_t best = 0;
    for (std::size_t i = 0; i < node.edges.size(); ++i) {
        const auto& edge = node.edges[i].stats;
        const double score = (edge.visits ? edge.mean_utility : fpu) + exploration * edge.prior / (1.0 + edge.visits);
        // 边按动作编号升序，同分同先验时保留最先遇到的边。
        if (score > best_score || (score == best_score && edge.prior > node.edges[best].stats.prior)) {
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
            node = *child;
        }
        backup(nodes_[node].initial);
    }
    return {};
}

LeafNodes SearchTree::pending_nodes(const LeafRequest& request) const {
    if (!pending_ || request != pending_) throw std::logic_error("stale leaf request");
    LeafNodes result{.child = static_cast<int64_t>(nodes_.size())};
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
    attach(make_node(prediction, legal_mask(legal), path_.size() == size_t(limits_.max_depth)));
}

void SearchTree::complete_terminal(const LeafRequest& request, TerminalScore score) {
    check_pending(request);
    if (score.value != (score.margin > 0) - (score.margin < 0))
        throw std::invalid_argument("inconsistent terminal score");
    attach(Node{.initial=estimate(score.value,score.margin,0), .terminal=true});
}

void SearchTree::attach(Node node) {
    const auto value = node.initial;
    const auto child = nodes_.size();
    nodes_.push_back(std::move(node));
    const auto step = path_.back();
    nodes_[step.parent].edges[step.edge].child = child;
    backup(value);
    pending_.reset();
}

void SearchTree::backup(SearchAverages sample) {
    auto update = [&](SearchAverages& avg, double n) {
        avg.mean_value += (sample.mean_value-avg.mean_value)/n;
        avg.mean_utility += (sample.mean_utility-avg.mean_utility)/n;
        avg.score_mean += (sample.score_mean-avg.score_mean)/n;
        avg.score_mean_sq += (sample.score_mean_sq-avg.score_mean_sq)/n;
    };
    ++backup_depths_[path_.size()];
    for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
        sample.mean_value *= -1;
        sample.mean_utility *= -1;
        sample.score_mean *= -1;
        auto& parent = nodes_[it->parent];
        auto& edge = parent.edges[it->edge].stats;
        if (!edge.visits && it->parent == 0) root_visited_mass_ += edge.prior;
        update(parent.backed,++parent.visits);
        update(edge,++edge.visits);
    }
}

std::vector<SearchEdgeStats> SearchTree::root_edges() const {
    std::vector<SearchEdgeStats> result;
    result.reserve(nodes_.front().edges.size());
    for (const auto& edge : nodes_.front().edges) {
        result.push_back(edge.stats);
    }
    return result;
}

}  // namespace xiaqi
