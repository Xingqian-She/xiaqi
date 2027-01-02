#include "mcts/search_tree.h"
#include <array>
#include <iostream>

int main() {
    using namespace xiaqi;
    const BoardSize size{13};
    SearchPrediction root{size};
    root.priors[0] = 0.6f;
    root.priors[1] = 0.4f;
    SearchTree tree(size, std::array{0, 1}, root, {.budget = 3, .max_depth = 2});
    while (auto request = tree.next_leaf()) {
        SearchPrediction leaf{tree.board_size()};
        const auto next = request->back() == 1 ? 2 : 1;
        leaf.priors[next] = 1;
        if (request->size() == 2) {
            leaf.value = 0.8f;
        } else if (request->front() == 0) {
            leaf.value = 0.6f;
        }
        std::cout << "path";
        for (auto action : *request) std::cout << ' ' << action;
        std::cout << "  leaf=" << leaf.value << '\n';
        tree.complete_leaf(request, leaf, std::array{next});
        for (const auto& edge : tree.root_edges()) {
            std::cout << "  action=" << edge.action << "  visits=" << edge.visits
                      << "  Q=" << edge.mean_value << '\n';
        }
    }
}
