import tempfile
import unittest
from pathlib import Path

import psycopg

from ..experiment import locked_experiment
from .store import open_database

# 对齐 small.toml 的 9 路规则。真实库负责分配 game_id。
TWO_PASSES = {"model_step": 121, "board_size": 9, "komi": 7.0, "ko_rule": "positional",
              "max_moves": 6, "move_count": 2, "black_result": -1, "end_reason": "two_passes",
              "record_text": "81 81:1\n81 81:1"}


class StoreTest(unittest.TestCase):
    def test_commits_rollback_paging_and_restart_on_workspace_mount(self):
        # Compose 将仓库挂载为 /workspace，在宿主的 build/ 中实际初始化并重开库。
        with tempfile.TemporaryDirectory(dir=Path("build").resolve(), prefix="test-pg-") as directory:
            runs = Path(directory)
            runs.chmod(0o755)
            with locked_experiment("store", new=True, runs=runs) as experiment:
                with self.assertRaisesRegex(FileNotFoundError, "postgresql"):
                    with open_database(experiment):
                        self.fail("resume created a cluster")
                with open_database(experiment, create=True) as store:
                    first = store.append_game(TWO_PASSES)
                    with self.assertRaises(psycopg.IntegrityError):
                        store.append_game({**TWO_PASSES, "record_text": None})
                    second = store.append_game(TWO_PASSES)
                    self.assertGreater(second, first)
            with locked_experiment("store", runs=runs) as experiment:
                with open_database(experiment) as store:
                    pages = list(store.pages(1))
                self.assertEqual(pages, [[{**TWO_PASSES, "game_id": second}], [{**TWO_PASSES, "game_id": first}]])
