#include "go_env/go_env.h"
#include "go_observation/root_observation.h"
#include <iostream>

int main() {
    xiaqi::GoEnv env({xiaqi::kBoard9});
    if (!env.play(40)) {  // 黑 E5
        return 1;
    }
    auto observation = xiaqi::root_observation(env);  // [18, 9, 9]，轮白
    std::cout << observation.sizes() << "  white=" << observation[17][0][0].item<float>() << '\n';
    std::cout << observation[1][4][4].item<float>() << '\n';  // 对方黑子，输出 1
    if (!env.play(env.board_size().pass())) return 1;
    auto after_pass = xiaqi::root_observation(env);
    std::cout << "black=" << after_pass[16][0][0].item<float>()
              << "  own E5 now=" << after_pass[0][4][4].item<float>()
              << "  one move ago=" << after_pass[2][4][4].item<float>() << '\n';
}
