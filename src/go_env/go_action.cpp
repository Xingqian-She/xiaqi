#include "go_env/go_action.h"

#include <algorithm>

namespace xiaqi {
namespace {

constexpr std::string_view kColumns = "ABCDEFGHJ";

char ascii_upper(char letter) {
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

}  // namespace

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
