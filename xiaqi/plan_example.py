"""修改已完成的计划步数，观察下一次更新前要完成的采集阶段。"""

from pathlib import Path

import xiaqi
from xiaqi.experiment.checkpoints import ModelState
from xiaqi.database.records import Round
from xiaqi.experiment.config import parse_config
from xiaqi.runtime.position import locate

path = Path(xiaqi.__file__).with_name("configs") / "plan_demo.toml"
config = parse_config(path.read_bytes(), "example")
for done in (0, 1, 2):
    update = config.plan.next_update(done)
    collects = [(stage.board_size, stage.min_games) for _, stage in update.collects]
    print(f"已更新 {done} 步，采集阶段（路数，最低盘数）{collects}，接着 {update.key.label()}")

# 第一轮的 9 路已有三盘，第二批还缺开局 1。试把 missing 改成 []。
key, stage = config.plan.next_update(0).collects[0]
turn = Round(id=2, version="v1", step=0, target=2, selected=[], missing=[1],
             board_size=stage.board_size, key=key, batch=2)
rounds = {(turn.version, key): turn}
model = ModelState(model_step=0, model_version="v1", game_id=0, plan_steps=0)
print(locate(lambda version, key: rounds.get((version, key)), config, model).description)
