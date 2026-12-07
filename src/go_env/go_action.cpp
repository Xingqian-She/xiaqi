#include "go_env/go_action.h"

#include <algorithm>

namespace xiaqi {
namespace {

constexpr std::string_view kColumns = "ABCDEFGHJ";

constexpr auto make_action_permutations() {
    std::array<ActionPermutation, kBoardSymmetries.size()> permutations{};
    constexpr int last = kBoardSize - 1;
    for (auto symmetry : kBoardSymmetries) {
        const int index = static_cast<int>(symmetry);
        auto& mapping = permutations[index];
        const bool mirror = index >= static_cast<int>(BoardSymmetry::Mirror);
        const int quarter_turns = index % 4;
        for (ActionId source = 0; source < kBoardPoints; ++source) {
            int row = source / kBoardSize;
            int col = source % kBoardSize;
            if (mirror) {
                col = last - col;
            }
            for (int turn = 0; turn < quarter_turns; ++turn) {
                const int next_row = last - col;
                col = row;
                row = next_row;
            }
            mapping[source] = row * kBoardSize + col;
        }
        mapping[kPass] = kPass;
    }
    return permutations;
}

char ascii_upper(char letter) {
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

}  // namespace

const ActionPermutation& action_permutation(BoardSymmetry symmetry) {
    static constexpr auto permutations = make_action_permutations();
    return permutations.at(static_cast<std::size_t>(symmetry));
}

std::optional<ActionId> action_id(int row, int col) {
    if (row < 0 || row >= kBoardSize || col < 0 || col >= kBoardSize) {
        return std::nullopt;
    }
    return row * kBoardSize + col;
}

std::optional<ActionId> parse_gtp_vertex(std::string_view vertex) {
    if (vertex.size() == 4 && std::ranges::equal(vertex, std::string_view{"PASS"}, {}, ascii_upper)) {
        return kPass;
    }
    if (vertex.size() != 2) {
        return std::nullopt;
    }
    const auto col = kColumns.find(ascii_upper(vertex[0]));
    if (col == std::string_view::npos) {
        return std::nullopt;
    }
    return action_id(vertex[1] - '1', static_cast<int>(col));
}

std::optional<std::string> format_gtp_vertex(ActionId action) {
    if (action == kPass) {
        return "pass";
    }
    if (action < 0 || action >= kBoardPoints) {
        return std::nullopt;
    }
    return std::string(1, kColumns[action % kBoardSize]) + std::to_string(action / kBoardSize + 1);
}

}  // namespace xiaqi
