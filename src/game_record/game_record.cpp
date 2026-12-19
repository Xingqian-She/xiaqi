#include "game_record/game_record.h"

#include <charconv>

namespace xiaqi {
namespace {

std::string_view next_token(std::string_view& line) {
    const auto start = line.find_first_not_of(" \t");
    if (start == line.npos) {
        return {};
    }
    line.remove_prefix(start);
    const auto token = line.substr(0, line.find_first_of(" \t"));
    line.remove_prefix(token.size());
    return token;
}

template <typename Integer>
Integer decimal(std::string_view token, std::string_view kind, std::size_t line) {
    if (!token.empty() && token.front() >= '0' && token.front() <= '9') {
        Integer value;
        const auto end = token.data() + token.size();
        const auto [ptr, error] = std::from_chars(token.data(), end, value);
        if (error == std::errc{} && ptr == end) {
            return value;
        }
    }
    throw RecordError("record_text", "invalid or overflowing " + std::string(kind), line);
}

void check_action(BoardSize size, ActionId action, std::size_t line) {
    if (!size.valid_action(action)) {
        throw RecordError("record_text", "action ID outside 0.." + std::to_string(size.pass()), line);
    }
}

void check_visit(BoardSize size, RootVisit visit, std::vector<bool>& seen, std::size_t line) {
    check_action(size, visit.action, line);
    if (visit.count == 0) {
        throw RecordError("record_text", "visit count must be positive", line);
    }
    if (seen[visit.action]) {
        throw RecordError("record_text", "duplicate candidate " + std::to_string(visit.action), line);
    }
    seen[visit.action] = true;
}

RecordedMove parse_line(BoardSize size, std::string_view text, std::size_t line) {
    RecordedMove move{decimal<ActionId>(next_token(text), "played action ID", line), {}};
    check_action(size, move.action, line);
    std::vector<bool> seen(size.action_count());
    for (auto token = next_token(text); !token.empty(); token = next_token(text)) {
        const auto colon = token.find(':');
        if (colon == token.npos) {
            throw RecordError("record_text", "expected candidate:count", line);
        }
        RootVisit visit{decimal<ActionId>(token.substr(0, colon), "candidate ID", line),
                        decimal<std::uint32_t>(token.substr(colon + 1), "visit count", line)};
        check_visit(size, visit, seen, line);
        move.visits.push_back(visit);
    }
    return move;
}

}  // namespace

RecordError::RecordError(std::string_view field, std::string_view reason,
                         std::optional<std::size_t> line)
    : std::invalid_argument(std::string(field) + (line ? " line " + std::to_string(*line) : "") +
                            ": " + std::string(reason)),
      field(field), line(line) {}

std::vector<RecordedMove> parse_record_text(BoardSize size, std::string_view text) {
    std::vector<RecordedMove> moves;
    while (!text.empty()) {
        const auto newline = text.find('\n');
        auto line = text.substr(0, newline);
        if (newline != text.npos && line.ends_with('\r')) {
            line.remove_suffix(1);
        }
        moves.push_back(parse_line(size, line, moves.size() + 1));
        if (newline == text.npos) {
            break;
        }
        text.remove_prefix(newline + 1);
    }
    return moves;
}

std::string serialize_record_text(BoardSize size, std::span<const RecordedMove> moves) {
    std::string text;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const auto& move = moves[index];
        const auto line = index + 1;
        check_action(size, move.action, line);
        if (index > 0) {
            text += '\n';
        }
        text += std::to_string(move.action);
        std::vector<bool> seen(size.action_count());
        for (auto visit : move.visits) {
            check_visit(size, visit, seen, line);
            text += ' ';
            text += std::to_string(visit.action);
            text += ':';
            text += std::to_string(visit.count);
        }
    }
    return text;
}

}  // namespace xiaqi
