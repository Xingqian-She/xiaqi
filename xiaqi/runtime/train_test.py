"""给回执核对直接提供固定 JSON 数据，不调用训练器或数据库。"""

import unittest
from unittest.mock import AsyncMock, Mock

from ..experiment.checkpoints import ModelState
from ..plan import NextUpdate, StageKey, Train
from .control import RunSummary
from .train import NeedGames, Stopped, Updated, train_step, training_result

BEFORE = ModelState(3, "old", 9, 2)
BATCHES = (dict(board_size=9, batch_size=4, mini_batch_size=2),
           dict(board_size=19, batch_size=2, mini_batch_size=1))
EVENT = dict(event="train_metrics", model_step=4, model_version="new", batches=list(BATCHES))
NINE = dict(board_size=9, window_count=3, required_windows=4, missing_windows=1)
BIG = dict(board_size=19, window_count=0, required_windows=4, missing_windows=4)


def reply(steps, **extra):
    return dict(ok=True, result=dict(completed_steps=steps, model_step=3 + steps, **extra))


class TrainingResultTest(unittest.TestCase):
    def test_three_outcomes_and_business_error(self):
        stop = dict(reply(0), ok=False, request_id="r1", error=dict(code="interrupted", message="stop"))
        self.assertIsInstance(training_result(stop, [], BEFORE, BATCHES, interrupted=True), Stopped)
        with self.assertRaisesRegex(RuntimeError, "r1 interrupted"):
            training_result(stop, [], BEFORE, BATCHES, interrupted=False)
        short = reply(0, deficits=[NINE, BIG])
        self.assertEqual(training_result(short, [], BEFORE, BATCHES, interrupted=False), NeedGames((NINE, BIG)))
        self.assertEqual(training_result(reply(1), [EVENT], BEFORE, BATCHES, interrupted=False),
                         Updated(4, "new", EVENT))

    def test_reject_invalid_counts_and_out_of_order_or_undeclared_pools(self):
        for rows in ([], [NINE, NINE], [BIG, NINE], [dict(NINE, board_size=13)],
                     [dict(NINE, window_count=-1)], [dict(NINE, missing_windows=0)],
                     [dict(NINE, required_windows=2, window_count=1)], [dict(NINE, missing_windows=True)]):
            with self.subTest(rows=rows), self.assertRaises(RuntimeError):
                training_result(reply(0, deficits=rows), [], BEFORE, BATCHES, interrupted=False)

    def test_metrics_and_final_result_must_agree(self):
        cases = [
            (reply(0), []), (reply(1), []), (reply(1), [EVENT, EVENT]), (reply(2), [EVENT]),
            (reply(0, deficits=[NINE]), [EVENT]), (reply(1, deficits=[BIG]), [EVENT]),
            (reply(1), [dict(EVENT, batches=list(reversed(BATCHES)))]),
            (reply(1), [dict(EVENT, model_step=3)]), (reply(1), [dict(EVENT, model_version="old")]),
            (dict(ok=True, result=dict(model_step=5, completed_steps=1)), [EVENT]),
            (dict(ok=True, result=dict(model_step=4, completed_steps=True)), [EVENT]),
        ]
        for response, events in cases:
            with self.subTest(response=response, events=events), self.assertRaises(RuntimeError):
                training_result(response, events, BEFORE, BATCHES, interrupted=False)


class TrainStepTest(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_and_incomplete_replies_never_advance_then_extra_step(self):
        run = Mock(summary=RunSummary(model=BEFORE))
        run.budget.completed = 0
        run.config.archive_interval_steps = 0
        run.interrupted.return_value = False
        update = NextUpdate((), StageKey(2, 1, 1), Train(1, BATCHES))
        run.execute = AsyncMock(side_effect=[reply(1), reply(0, deficits=[NINE])])
        with self.assertRaises(RuntimeError):
            await train_step(run, update, 12, advance=True)
        need = await train_step(run, update, 12, advance=True)
        self.assertEqual(need, NeedGames((NINE,)))
        self.assertEqual(run.summary.model, BEFORE)
        self.assertEqual(run.budget.completed, 0)
        run.writer.record.assert_not_called()
        run.log.write.assert_not_called()

        async def complete(command, receive, **kwargs):
            self.assertEqual(kwargs["progress"], dict(game_id=12, plan_steps=2))
            receive(EVENT)
            return reply(1)

        run.execute = complete
        await train_step(run, update, 12, advance=False)
        self.assertEqual(run.summary.model, ModelState(4, "new", 12, 2))
        self.assertEqual(run.summary.windows_by_size, {9: 4, 19: 2})
        self.assertEqual(run.budget.completed, 1)
        run.writer.record.assert_called_once_with(EVENT)
