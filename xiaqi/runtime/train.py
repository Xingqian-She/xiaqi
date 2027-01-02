"""向引擎请求一整步。只有最终回执和该步指标全部相符才提交进度。"""

from dataclasses import asdict, dataclass

from ..engine.client import Message, result
from ..events import warn
from ..experiment.checkpoints import ModelState
from ..plan import NextUpdate
from .control import RunControl


@dataclass(frozen=True)
class Stopped:
    """收到安全停止，本步尚未开始，没有指标。"""


@dataclass(frozen=True)
class Updated:
    """引擎完成的一步及其唯一的指标事件。"""

    model_step: int
    model_version: str
    metrics: Message


@dataclass(frozen=True)
class NeedGames:
    """尚未抽样。按本次请求顺序给出所有缺起点的池。"""

    deficits: tuple[Message, ...]

    def __post_init__(self) -> None:
        if not self.deficits:
            raise ValueError("缺池结果至少需要一项缺口")


def _check_deficits(rows: list[Message], batches: tuple[dict[str, int], ...]) -> NeedGames:
    # 门槛由引擎决定。这里只核对缺口的含义及顺序，防止无限补错池。
    requested = iter(batches)
    for row in rows:
        size = row.get("board_size")
        spec = next((b for b in requested if b["board_size"] == size), None)
        count, required, missing = (row.get(k) for k in ("window_count", "required_windows", "missing_windows"))
        if (spec is None or not all(type(v) is int for v in (size, count, required, missing))
                or not 0 <= count < required or required < spec["batch_size"] or missing != required - count):
            raise RuntimeError(f"训练缺口与请求不符：{row}")
    return NeedGames(tuple(rows))


def training_result(reply: Message, events: list[Message], model: ModelState,
                    batches: tuple[dict[str, int], ...], *, interrupted: bool) -> Stopped | Updated | NeedGames:
    """核对一步请求的最终回执和指标，不写进度。仅本次停止导致的中断可作为正常结果。

    零步必须保持全局步且无指标。完整一步必须有新版本和按请求顺序排列的各池指标。
    引擎报错、缺失或自相矛盾的回执抛 RuntimeError。
    """
    if not interrupted and reply.get("ok") is False:
        result(reply)  # 保留引擎原错误码和请求编号。
    state = reply.get("result")
    expected_ok = not interrupted
    if not isinstance(state, dict) or reply.get("ok") is not expected_ok:
        raise RuntimeError(f"训练回执的成功标记或结果无效：{reply}")
    completed = state.get("completed_steps")
    step = state.get("model_step")
    if type(completed) is not int or type(step) is not int:
        raise RuntimeError(f"训练回执缺少有效步数：{reply}")
    if completed == 0 and step == model.model_step and not events:
        if interrupted and "deficits" not in state:
            return Stopped()
        rows = state.get("deficits")
        if not interrupted and isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
            return _check_deficits(rows, batches)
    if (interrupted or completed != 1 or step != model.model_step + 1 or len(events) != 1
            or "deficits" in state):
        raise RuntimeError(f"训练更新回执不一致，收到 {len(events)} 条指标：{reply}")
    metrics = events[0]
    actual = metrics.get("batches")
    if (metrics.get("event") != "train_metrics" or type(metrics.get("model_step")) is not int
            or metrics["model_step"] != step
            or not isinstance(actual, list) or len(actual) != len(batches)
            or any(not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] != v for k, v in spec.items())
                   for spec, row in zip(batches, actual))):
        raise RuntimeError(f"第 {step} 步训练指标与请求不符")
    version = metrics.get("model_version")
    if not isinstance(version, str) or not version or version == model.model_version:
        raise RuntimeError("完整更新未产生新权重版本")
    return Updated(step, version, metrics)


async def train_step(run: RunControl, update: NextUpdate, game_id: int, *,
                     advance: bool) -> Stopped | Updated | NeedGames:
    """game_id 是本步看见的棋谱水位。advance 指定是否计入计划，额外纯训练只推进全局步。

    停止或缺池时原进度不变。收到完整回执后才交付曲线、触发周期归档。通信和回执错误向上传播。
    """
    batches = update.train.batches
    model = run.summary.model
    progress = {"game_id": game_id, "plan_steps": model.plan_steps + int(advance)}
    events = []
    reply = await run.execute("train", events.append, batches=batches, steps=1, progress=progress)
    outcome = training_result(reply, events, model, batches, interrupted=run.interrupted(reply))
    if not isinstance(outcome, Updated):
        return outcome

    run.summary.model = ModelState(outcome.model_step, outcome.model_version, **progress)
    totals = run.summary.windows_by_size
    for batch in outcome.metrics["batches"]:
        size = batch["board_size"]
        totals[size] = totals.get(size, 0) + batch["batch_size"]
    run.budget.completed += 1
    run.log.write("plan_update", {**asdict(update.key), **progress, "advance": advance,
                                  "model_step": outcome.model_step, "model_version": outcome.model_version,
                                  "batches": batches})
    try:
        run.writer.record(outcome.metrics)
    except Exception as exc:
        warn(f"TensorBoard 指标交付失败：{exc}")
    interval = run.config.archive_interval_steps
    if interval and outcome.model_step % interval == 0:
        await run.export()
    return outcome
