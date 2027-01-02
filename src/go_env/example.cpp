#include "go_env/go_env.h"
#include <iostream>

int main() {
    xiaqi::GoEnv env({xiaqi::kBoard9});
    const auto corner = env.board_size().parse_gtp_vertex("A1").value();
    for (auto vertex : {"A2", "A1", "B1", "pass", "pass"}) {
        const auto action = env.board_size().parse_gtp_vertex(vertex);
        if (!action || !env.play(*action)) {
            std::cerr << "cannot play " << vertex << '\n';
            return 1;
        }
        std::cout << "played " << vertex << "  A1 occupied=" << env.board()[corner].has_value()
                  << "  legal next=" << env.is_legal(corner) << '\n';
    }
    if (const auto result = env.result()) {
        std::cout << env.move_count() << ' ' << result->black_result << ' '
                  << result->black_margin.value() << '\n';
    } else {
        std::cout << "next actions=" << env.legal_actions().size() << '\n';
    }
}
