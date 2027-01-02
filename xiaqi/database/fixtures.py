"""可重放的小棋谱，仅供测试。"""

# 对齐 small.toml 的 9 路规则。真实库负责分配 game_id。
TWO_PASSES = {"model_step": 121, "board_size": 9, "komi": 7.0, "ko_rule": "positional",
              "max_moves": 6, "move_count": 2, "black_result": -1, "end_reason": "two_passes",
              "record_text": "81 81:1\n81 81:1"}
