# 棋谱编解码

`parse_record_text(size, text)` 将一盘逐手文本读成拥有数据的 `RecordedMove` 序列，`serialize_record_text(size, moves)` 将它写回。`GameRecord` 对应数据库中的一行，`rules` 保存本盘的尺寸、贴目和实际手数上限。CMake 目标为 `game_record`。[公开契约](game_record.h) · [实现](game_record.cpp) · [往返和错误行号测试](game_record_test.cpp) · [棋谱格式](../../xiaqi/database/棋谱格式.md#逐手正文)

逐手正文单独看无法确定尺寸。读写时使用 `record.rules.board_size` 或 `env.board_size()`。实走和候选都在 0 到 N² 之间，N² 是 pass。[尺寸与坐标](../go_env/README.md#棋盘尺寸与动作)

每行的第一个编号是实走动作，其余条目是落子前的原始访问次数。每个计数范围为 1 到 4294967295。候选的输入顺序会保留，只有实走动作的一行读为空访问列表。写出时行间使用 LF，读取也接受 CRLF 和末尾换行。

```cpp
#include "game_record/game_record.h"
#include <iostream>

int main() {
    const xiaqi::BoardSize size{13};
    const auto moves = xiaqi::parse_record_text(size, "81 81:3 169:1\r\n169\r\n");
    std::cout << xiaqi::serialize_record_text(size, moves) << '\n';
}
```

输出的两行分别是 `81 81:3 169:1` 和 `169`，对应 D7 和 pass。解析或写出无效的逐手数据会抛出 `RecordError`，可读出 `field`、从 1 起算的 `line` 和 `what()`。棋规合法性由[整盘复盘](../game_replay/README.md)检查。

按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L game_record --output-on-failure`。
