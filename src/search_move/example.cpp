#include "search_move/search_move.h"
#include <iostream>

int main() {
    using namespace xiaqi;
    GoEnv env({kBoard9});
    const RootEvaluator evaluate = [size = env.board_size()](const torch::Tensor&) {
        SearchPrediction pass{size};
        pass.priors[size.pass()] = 1;
        return RootEvaluation{pass, [pass](std::span<const ActionId>) { return pass; }};
    };
    std::vector<RecordedMove> moves;
    while (auto result = search_and_play(env, evaluate, {.budget = 1, .max_depth = 1})) {
        moves.push_back(result->move);
    }
    std::cout << serialize_record_text(env.board_size(), moves) << '\n';
}
