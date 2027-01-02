"""宿主参数与容器边界。实际 Docker 调用另见 tryout.smoke。"""

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launch
from . import runner


def trial(*args):
    options = launch.parser(host=True).parse_args(["try", *args])
    return runner.prepare(options, tty=False)


class TrialTest(unittest.TestCase):
    def test_catalog_is_local(self):
        with patch("subprocess.check_output") as docker, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(launch.main(["try", "--list"]), 0)
            for name, (source, target) in runner.EXAMPLES.items():
                self.assertIn(source, out.getvalue())
                self.assertEqual(trial(name).target, target)
                self.assertTrue((runner.ROOT / source).is_file())
            for name in runner.FILE_ONLY:
                self.assertIn(name, out.getvalue())
                self.assertEqual(trial(name, "--file", "-").target, name)
            docker.assert_not_called()

    def test_reject_invalid_files_before_start(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "other").mkdir()
            items = [root / "x.py", root / "other/x.py"]
            for path in items:
                path.touch()
            for args in ([], ["python"], ["game_json"], ["missing"], ["plan", "--timeout", "0"],
                         ["plan", "--input", folder], ["plan", "--input", str(root / "missing")],
                         ["mcts", "--file", str(items[0])],
                         ["plan", "--input", str(items[0]), "--input", str(items[1])]):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    trial(*args)

    def test_compiler_and_program_have_separate_mounts(self):
        with (tempfile.TemporaryDirectory() as folder,
              patch("subprocess.check_output", return_value="sha256:fake"),
              patch.object(runner, "_container", side_effect=[0, 42]) as start):
            data = Path(folder) / "输入 one, two.json"
            data.touch()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.run(trial("mcts", "--input", str(data)), "dev"), 42)
            build, run = start.call_args_list
            self.assertNotIn(data.name, str(build.args))
            self.assertIn("/cache", str(build.args))
            self.assertNotIn("/cache", str(run.args))
            self.assertNotIn("/project", str(run.args))
            self.assertNotIn("--gpus", run.args[1])
            self.assertIn(f"/input/{data.name}", str(run.args))
            for call in (build, run):
                for arg in call.args[1]:
                    if arg.startswith("type=bind,"):
                        self.assertTrue(arg.endswith(",readonly"))
                        self.assertNotIn("dst=/workspace", arg)

    def test_build_failure_stops_before_runtime(self):
        with (patch("subprocess.check_output", return_value="sha256:fake"),
              contextlib.redirect_stderr(io.StringIO()),
              patch.object(runner, "_container", return_value=5) as start):
            self.assertEqual(runner.run(trial("go_env"), "dev"), 5)
            start.assert_called_once()

    def test_missing_image_preserves_source_and_never_falls_back_to_dev(self):
        with (patch("subprocess.check_output", return_value="dev\n"),
              patch("subprocess.run") as inspect,
              patch("subprocess.Popen") as build,
              patch.object(runner, "run", return_value=0) as execute):
            inspect.return_value.returncode = 1
            build.return_value.wait.side_effect = [6, 0]
            args = ["try", "python", "--file", "-"]
            self.assertEqual(launch.main(args), 6)
            execute.assert_not_called()
            self.assertEqual(launch.main(args), 0)
            self.assertEqual(build.call_count, 2)
            for call in build.call_args_list:
                self.assertEqual(call.args[0], ["docker", "compose", "build", "dev"])
                self.assertEqual(call.kwargs["stdin"], subprocess.DEVNULL)
                self.assertIsNotNone(call.kwargs["stdout"])
            execute.assert_called_once()
            self.assertIsNone(execute.call_args.args[0].source)

    def test_timeout_and_interrupt_only_stop_the_current_container(self):
        for reason, code in [(subprocess.TimeoutExpired("docker", 1), 124), (KeyboardInterrupt(), 130)]:
            with (patch("subprocess.Popen") as popen, patch("subprocess.run") as cleanup,
                  contextlib.redirect_stderr(io.StringIO())):
                popen.return_value.wait.side_effect = [reason, 0]
                self.assertEqual(runner._container("image", [], ["probe"], timeout=1), code)
                argv = popen.call_args.args[0]
                self.assertEqual(argv[argv.index("--network") + 1], "none")
                self.assertIn("--read-only", argv)
                name = argv[argv.index("--name") + 1]
                self.assertEqual(cleanup.call_args.args[0], ["docker", "rm", "-f", name])
