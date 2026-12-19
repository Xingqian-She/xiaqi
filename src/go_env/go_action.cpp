#include "go_env/go_action.h"

#include <charconv>
#include <utility>
#include <vector>

namespace xiaqi {
namespace {

struct Tables {
    std::vector<std::vector<ActionId>> adjacent;
    std::array<std::vector<ActionId>, kBoardSymmetries.size()> permutations;
};

Tables make_tables(BoardSize size) {
    Tables tables;
    const int n = size.side();
    const int last = n - 1;
    constexpr std::pair<int, int> steps[] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    tables.adjacent.resize(size.points());
    for (ActionId p = 0; p < size.points(); ++p) {
        for (auto [dr, dc] : steps) {
            if (auto neighbor = size.action_id(p / n + dr, p % n + dc)) {
                tables.adjacent[p].push_back(*neighbor);
            }
        }
    }
    for (auto symmetry : kBoardSymmetries) {
        const int index = static_cast<int>(symmetry);
        auto& mapping = tables.permutations[index];
        mapping.resize(size.action_count());
        const bool mirror = index >= static_cast<int>(BoardSymmetry::Mirror);
        const int quarter_turns = index % 4;
        for (ActionId source = 0; source < size.points(); ++source) {
            int row = source / n;
            int col = source % n;
            if (mirror) {
                col = last - col;
            }
            for (int turn = 0; turn < quarter_turns; ++turn) {
                const int next_row = last - col;
                col = row;
                row = next_row;
            }
            mapping[source] = row * n + col;
        }
        mapping[size.pass()] = size.pass();
    }
    return tables;
}

const Tables& tables_for(std::size_t index) {
    static const auto tables = [] {
        std::array<Tables, kBoardSides.size()> result;
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = make_tables(BoardSize{kBoardSides[i]});
        }
        return result;
    }();
    return tables[index];
}

char ascii_upper(char letter) {
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

}  // namespace

std::span<const ActionId> BoardSize::neighbors(ActionId point) const {
    return tables_for(index_).adjacent.at(point);
}

std::span<const ActionId> BoardSize::action_permutation(BoardSymmetry symmetry) const {
    return tables_for(index_).permutations.at(static_cast<std::size_t>(symmetry));
}

std::optional<ActionId> BoardSize::action_id(int row, int col) const {
    if (row < 0 || row >= side() || col < 0 || col >= side()) {
        return std::nullopt;
    }
    return row * side() + col;
}

std::string_view BoardSize::columns() const {
    return std::string_view{"ABCDEFGHJKLMNOPQRST"}.substr(0, side());
}

std::optional<ActionId> BoardSize::parse_gtp_vertex(std::string_view vertex) const {
    if (vertex.size() == 4 && std::ranges::equal(vertex, std::string_view{"PASS"}, {}, ascii_upper)) {
        return pass();
    }
    if (vertex.size() < 2 || vertex[1] < '1' || vertex[1] > '9') {
        return std::nullopt;
    }
    const auto col = columns().find(ascii_upper(vertex[0]));
    int row;
    const auto end = vertex.data() + vertex.size();
    const auto [ptr, error] = std::from_chars(vertex.data() + 1, end, row);
    if (col == std::string_view::npos || error != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return action_id(row - 1, static_cast<int>(col));
}

std::optional<std::string> BoardSize::format_gtp_vertex(ActionId action) const {
    if (action == pass()) {
        return "pass";
    }
    if (!valid_action(action)) {
        return std::nullopt;
    }
    return std::string(1, columns()[action % side()]) + std::to_string(action / side() + 1);
}

}  // namespace xiaqi
