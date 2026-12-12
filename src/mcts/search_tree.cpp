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
    if (budget <= 0 || max_depth < 0) {
        throw std::invalid_argument("expected positive budget and nonnegative maximum depth");
    }
}

size_t SearchLimits::depth_bins() const {
    validate();
    return 1 + size_t(max_depth ? std::min(max_depth, budget) : budget);
}

SearchTree::SearchTree(std::span<const ActionId> legal_actions, const SearchPrediction& root, SearchLimits limits)
    : limits_(limits) {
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
            return {edge.stats, child.value, child.terminal};
        }
    }
    throw std::invalid_argument("expected a visited root action");
}

double SearchTree::search_value() const {
    if (!completed_simulations()) throw std::logic_error("root has no backed-up value");
    double sum = 0;
    for (const auto& edge : nodes_.front().edges) sum += edge.stats.visits * edge.stats.mean_value;
    return sum / completed_simulations();
}

SearchTree::Node SearchTree::make_node(const SearchPrediction& prediction, const std::bitset<kActionCount>& candidates,
                                       bool at_depth_limit) {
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

    Node node{.value = prediction.value};
    if (at_depth_limit) {
        return node;
    }
    const auto count = candidates.count();
    node.edges.reserve(count);
    for (ActionId action = 0; action < kActionCount; ++action) {
        if (candidates[action]) {
            const double prior = candidate_mass > 0 ? prediction.priors[action] / candidate_mass : 1.0 / count;
            node.edges.push_back({{action, prior, 0, 0.0}, std::nullopt});
        }
    }
    return node;
}

std::size_t SearchTree::select_edge(const Node& node) {
    constexpr double c_init = 1.25;
    constexpr double c_base = 19652;
    const double exploration = std::sqrt(node.visits) * (c_init + std::log1p((node.visits + 1.0) / c_base));
    double best_score = -std::numeric_limits<double>::infinity();
    std::size_t best = 0;
    for (std::size_t i = 0; i < node.edges.size(); ++i) {
        const auto& edge = node.edges[i].stats;
        const double score = edge.mean_value + exploration * edge.prior / (1.0 + edge.visits);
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
        backup(nodes_[node].value);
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

void SearchTree::complete_leaf(const LeafRequest& request, const SearchPrediction& prediction) {
    check_pending(request);
    attach(make_node(prediction, std::bitset<kActionCount>().set(), path_.size() == size_t(limits_.max_depth)));
}

void SearchTree::complete_leaf(const LeafRequest& request, const SearchPrediction& prediction,
                               std::span<const ActionId> legal) {
    check_pending(request);
    attach(make_node(prediction, legal_mask(legal), path_.size() == size_t(limits_.max_depth)));
}

void SearchTree::complete_terminal(const LeafRequest& request, int value) {
    check_pending(request);
    if (value < -1 || value > 1) throw std::invalid_argument("invalid terminal result");
    attach(Node{.value=static_cast<float>(value), .terminal=true});
}

void SearchTree::attach(Node node) {
    const auto value = node.value;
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
        value = -value;
        auto& parent = nodes_[it->parent];
        auto& edge = parent.edges[it->edge].stats;
        ++parent.visits;
        ++edge.visits;
        edge.mean_value += (value - edge.mean_value) / edge.visits;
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
