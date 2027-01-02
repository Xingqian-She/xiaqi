"""日志边界与时钟检查只依赖原始事件。"""

import unittest

from .throughput import measurements


def events(*kinds):
    return [dict(kind=k, run_id="one", monotonic=i) for i, k in enumerate(kinds)]


class MeasurementsTest(unittest.TestCase):
    def test_new_and_previous_benchmark_formats_are_separate(self):
        for run in (events("benchmark_start", "send"), events("send", "probe_summary"),
                    events("send", "receive", "warmup", "timed_games")):
            older = dict(kind="start", run_id="two")
            self.assertEqual(list(measurements(iter([*run, older]))), [
                dict(kind="unavailable", run_id="one", reason="benchmark"),
                dict(kind="unavailable", run_id="two", reason="missing_monotonic"),
            ])

    def test_unknown_or_combined_runs_are_not_skipped(self):
        for run in (events("send", "receive"), events("finish", "warmup"),
                    events("benchmark_start", "plan_update"), events("start", "start"),
                    events("start", "benchmark_start"), events("probe", "finish")):
            with self.subTest(run=run), self.assertRaises(ValueError):
                list(measurements(run))

    def test_clock_cannot_disappear_in_a_timed_run(self):
        start, finish = events("start", "finish")
        del finish["monotonic"]
        with self.assertRaisesRegex(ValueError, "单调时间"):
            list(measurements([start, finish]))
