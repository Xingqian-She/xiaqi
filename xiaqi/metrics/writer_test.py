"""真实 TensorBoard 事件回读。"""

import tempfile
import unittest
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .writer import TrainingWriter, scalars


def metrics(step, loss):
    policy = {"weight": 1, "full": {"count": 3, "mean": 2},
              "by_depth": [{"count": 1, "mean": 4}, {"count": 2, "mean": 1}, {"count": 0, "mean": 0}]}
    value = {"weight": 1, "full": {"count": 2, "mean": loss - 2},
             "by_depth": [{"count": 1, "mean": 0}, {"count": 1, "mean": 2 * (loss - 2)}, {"count": 0, "mean": 0}]}
    return {"event": "train_metrics", "model_step": step, "learning_rate": .0002, "total_loss": loss,
            "gradient_norm": 4., "clipped": True, "heads": {"policy": policy, "value": value}}


class MetricsTest(unittest.TestCase):
    def test_weighted_mean_missing_labels_and_real_zero(self):
        event = metrics(1, 4)
        values = scalars(event)
        self.assertEqual(values["loss/policy/full"], 2)
        self.assertEqual(values["contribution/policy/d00_ROOT"], 4/3)
        self.assertEqual(values["contribution/policy/d01"], 2/3)
        self.assertEqual(values["labels/policy/d02"], 0)
        self.assertNotIn("loss/policy/d02", values)
        self.assertEqual(values["loss/value/d00_ROOT"], 0)
        self.assertAlmostEqual(sum(v for k, v in values.items() if k.startswith("contribution/")), event["total_loss"])
        event["heads"]["policy"] = {"weight": 1, "full": {"count": 0, "mean": 0},
                                    "by_depth": [{"count": 0, "mean": 0}] * 3}
        event.update(peak_allocated_bytes=1024, total_loss=2)
        values = scalars(event)
        self.assertEqual(values["cuda/peak_allocated_bytes"], 1024)
        self.assertEqual(values["labels/policy/full"], 0)
        self.assertNotIn("loss/policy/full", values)
        self.assertNotIn("contribution/policy/d00_ROOT", values)
        self.assertAlmostEqual(sum(v for k, v in values.items() if k.startswith("contribution/")), event["total_loss"])

    def test_resume_hides_orphaned_points_including_first_repeated_step(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            writer = TrainingWriter(root, None)
            for step in [119, 120, 121, 122]:
                writer.record(metrics(step, 4))
            writer.flush()
            writer.close()
            resumed = TrainingWriter(root, 120)
            resumed.record(metrics(121, 3))
            resumed.close()
            events = EventAccumulator(str(root / "tensorboard")).Reload()
            self.assertEqual([(x.step, x.value) for x in events.Scalars("loss/total")],
                             [(119, 4), (120, 4), (121, 3)])
            self.assertIn("labels/policy/d02", events.Tags()["scalars"])
            self.assertNotIn("loss/policy/d02", events.Tags()["scalars"])
            self.assertIn("custom_scalars__config__", events.Tags()["tensors"])
