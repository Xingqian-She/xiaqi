#include "search.h"

#include "go_observation/root_observation.h"
#include "model/search_inference.h"

#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace validation {
namespace {
std::vector<SearchPrediction> predictions(const ModelOutput& out) {
    auto packed = torch::cat({out.logits.select(1, 0).softmax(-1), out.v}, 1).cpu().contiguous();
    const int width = kBoard9.action_count();
    if (packed.size(1) != width + 1) throw std::logic_error("expected [B,82+1]");
    auto p = packed.const_data_ptr<float>();
    std::vector<SearchPrediction> rows;
    for (int i = 0; i < packed.size(0); ++i, p += width + 1) {
        auto& row = rows.emplace_back(kBoard9, p[width]);
        std::copy_n(p, width, row.priors.begin());
    }
    return rows;
}

// 每槽一棵树。计数直接取自请求和真实回传，不把重复命中已知终局当成新叶。
struct Slot {
    SearchTree tree;
    LeafRequest request;
    LeafNodes nodes;
    RuleLeaf leaf;
    std::map<int64_t, torch::Tensor> anchors;
    std::map<int, int> predicted, terminals, suffixes;
    Json samples = Json::array();

    Slot(const GoEnv& env, const SearchPrediction& p, Method spec, torch::Tensor memory)
        : tree(kBoard9, env.legal_actions(), p, {spec.budget, spec.depth}) {
        anchors.emplace(0, std::move(memory));
    }

    // 同一批 BranchInput 必须同属真实根后缀、段起点或新段后缀。
    int next(const GoEnv& env, Method spec) {
        while ((request = tree.next_leaf())) {
            int d = static_cast<int>(request->size());
            leaf = replay_search_leaf(env, *request, spec.depth, spec.segment);
            if (leaf.terminal_value) {
                ++terminals[d];
                tree.complete_terminal(request, *leaf.terminal_value);
                continue;
            }
            ++predicted[d];
            ++suffixes[d - leaf.anchor_depth];
            nodes = tree.pending_nodes(request);
            if (leaf.observation.defined()) return 1;
            return leaf.anchor_depth == 0 ? 0 : 2;
        }
        return -1;
    }
};

Json bins(const std::map<int, int>& counts) {
    Json result = Json::object();
    for (auto [d,n] : counts) result[std::to_string(d)] = n;
    return result;
}

void finish(Json& row, GoEnv env, const Slot& slot) {
    const auto& tree = slot.tree;
    std::mt19937_64 rng;
    const auto move = finish_search_move(env, tree, 0, rng);
    std::map<int, int> backups;
    int d = 0;
    for (int n : tree.backup_depths()) {
        if (n) backups[d] = n;
        ++d;
    }
    auto visits = Json::array();
    for (auto [a, n] : move.move.visits) {
        auto child = tree.visited_action(a);
        visits.push_back({a, n, child.edge.mean_value, child.child_value, child.terminal});
    }
    row["action"] = move.move.action;
    row["search"] = {{"budget", move.budget}, {"visits", visits}, {"value", tree.search_value()},
                     {"backups", bins(backups)}, {"predicted", bins(slot.predicted)},
                     {"terminals", bins(slot.terminals)}, {"suffixes", bins(slot.suffixes)},
                     {"reencoded", slot.suffixes.contains(0) ? slot.suffixes.at(0) : 0}};
    if (!slot.samples.empty()) row["search"]["samples"] = slot.samples;
}
}  // namespace

GoEnv replay(GoRules rules, const std::vector<int>& actions) {
    GoEnv env(rules);
    for (auto a : actions)
        if (!env.play(a)) throw std::invalid_argument("illegal action at ply " + std::to_string(env.move_count()));
    return env;
}

Json ending(const GoEnv& env) {
    const auto result = env.result().value();
    return {{"black_result",result.black_result}, {"black_margin",result.black_margin.value()},
            {"end_reason",engine::end_reason_name(result.reason)}};
}

Json direct(const GoEnv& env, const SearchPrediction& p) {
    const auto legal = env.legal_actions();
    if (legal.empty() || p.priors.size() != size_t(env.board_size().action_count()) ||
        !std::isfinite(p.value) || std::abs(p.value) > 1 ||
        std::ranges::any_of(p.priors, [](float v){ return !std::isfinite(v) || v < 0; }))
        throw std::invalid_argument("invalid root prediction or terminal root");
    double all = std::accumulate(p.priors.begin(), p.priors.end(), 0.);
    if (all <= 0) throw std::invalid_argument("empty policy");
    double mass = 0;
    for (int a : legal) mass += p.priors[a];
    std::vector<double> q;
    for (int a : legal) q.push_back(mass ? p.priors[a] / mass : 1. / legal.size());
    const int best = legal[std::ranges::max_element(q) - q.begin()];
    return {{"ply", env.move_count()}, {"player", env.to_play() == Player::Black ? 1 : -1},
            {"legal", legal}, {"prior", q}, {"value", p.value}, {"illegal_mass", (all-mass)/all},
            {"fallback", mass == 0}, {"root_choice", best}, {"action", best}, {"root_encodings", 1}};
}

Json decide(PolicyValueModel& model, const std::vector<GoEnv>& roots, Method spec) {
    if (roots.empty() || spec.budget < 0 || spec.depth < 0 || (spec.budget && spec.segment < 1))
        throw std::invalid_argument("invalid decision batch");
    c10::InferenceMode guard;
    model.eval();
    int count = static_cast<int>(roots.size());
    std::vector<torch::Tensor> obs;
    for (const auto& env : roots) {
        if (env.result() || env.board_size() != kBoard9) throw std::invalid_argument("invalid root");
        obs.push_back(root_observation(env));
    }
    // A 与搜索方走相同的 ROOT 前向，A 不申请叶、不建树。
    SearchInference inference(model, 9, count, std::max(1, spec.budget), std::max(1, spec.segment), true);
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    auto memory = inference.encode(torch::stack(obs));
    auto batch = inference.prepare_encoded(indices, memory);
    auto priors = predictions(batch.predictions);
    auto result = Json::array();
    for (int i : indices) result.push_back(direct(roots[i], priors[i]));
    if (!spec.budget) return result;

    std::vector<std::unique_ptr<Slot>> slots;
    for (int i : indices) slots.push_back(std::make_unique<Slot>(roots[i], priors[i], spec, memory[i]));
    int remaining = count;
    while (remaining) {
        std::array<std::vector<int>, 3> groups;
        for (int i : indices) {
            if (!slots[i]) continue;
            auto& slot = *slots[i];
            int kind = slot.next(roots[i], spec);
            if (kind >= 0) groups[kind].push_back(i);
            else {
                finish(result[i], roots[i], slot);
                slots[i].reset();
                --remaining;
            }
        }
        for (int kind = 0; kind < 3; ++kind) {
            const auto& group = groups[kind];
            if (group.empty()) continue;
            std::vector<BranchInput> inputs;
            std::vector<torch::Tensor> tensors;
            for (int i : group) {
                auto& slot = *slots[i];
                auto anchor = slot.leaf.anchor_depth;
                auto actions = std::span<const int>(*slot.request).subspan(anchor);
                auto parents = std::span<const int64_t>(slot.nodes.ancestors).subspan(anchor);
                inputs.push_back({batch.handles[i], actions, parents, slot.nodes.child});
                tensors.push_back(kind == 1 ? slot.leaf.observation : slot.anchors.at(parents.front()));
            }
            auto states = torch::stack(tensors);
            if (kind == 1) states = inference.encode(states);
            auto rows = predictions(inference.evaluate_segment(inputs, states));
            for (size_t r = 0; r < group.size(); ++r) {
                auto& slot = *slots[group[r]];
                int d = static_cast<int>(slot.request->size());
                if (spec.sample && slot.predicted.at(d) == 1) {
                    slot.samples.push_back({{"path", *slot.request}, {"p", rows[r].priors}, {"v", rows[r].value}});
                }
                // 段长 1 或抵达深度上限时，这份记忆不会再被后缀读取。
                if (kind == 1 && spec.segment > 1 && (!spec.depth || slot.request->size() < size_t(spec.depth)))
                    slot.anchors.emplace(slot.nodes.child, states[r].clone());
                slot.tree.complete_leaf(slot.request, rows[r], slot.leaf.legal);
            }
        }
    }
    return result;
}
}  // namespace validation
