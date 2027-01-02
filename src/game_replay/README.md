# 整盘复盘

`replay_game(const GameRecord&)` 通过[棋谱编解码](../game_record/README.md)读取动作和根访问次数，用 [GoEnv](../go_env/README.md) 逐手校验，返回拥有盘面历史的 `ReplayedGame`。CMake 目标为 `game_replay`。[公开契约](game_replay.h) · [实现](game_replay.cpp) · [棋规与元信息测试](game_replay_test.cpp)

运行 `python launch.py try game_replay`。[示例](example.cpp)复盘两手 19 路棋。把第二手从 `360` 改成 `81`，可以看到同一点重复落子在第 2 手被拒绝。

按 `record.rules.board_size` 复盘，支持[9 至 19 路的奇数棋盘](../go_env/README.md#棋盘尺寸与动作)。这里黑 F5、白 T19，第 2 手达到本盘上限，黑白各占一点，贴目为零，输出 `2 3 0`。`game.board_size()` 给出解释每个动作的尺寸，`game.rules()` 保留实际贴目和上限。

`board_history()[t]` 和 `to_play_history()[t]` 共同描述实走了 `t` 手后的局面。当 `t<T` 时，`moves()[t]` 保存从这个局面出发的实走及落子前访问次数。`t=T` 是终局。认输时由该局面轮到的一方认输，零手认输也有一个初始盘面。

`game.result().black_margin` 给出按本盘贴目结算的黑方净分差，认输时为空。复盘和评测可展示实算目数。训练用 `game.result().outcome_for(player)` 取得指定一方的胜负。[标签示例](../training_window/README.md)

元信息不符会抛出带字段名的 `RecordError`。正文格式、非法实走、非法候选或终局后多走会同时报告行号。按根目录说明构建后，运行 `docker compose run --rm -T dev ctest --test-dir build -L game_replay --output-on-failure`。
