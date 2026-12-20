"""宿主机只拼装 argv。测试可在宿主或 Linux 容器直接运行，不启动 Docker。"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launch


def command(*argv, tty=False):
    args = launch.parser(host=True).parse_args(argv)
    return launch.container_command(args, list(argv), tty=tty)


class LaunchTest(unittest.TestCase):
    def test_local_maintenance(self):
        self.assertEqual(command("inspect", "demo")[-4:], ["-m", "xiaqi", "inspect", "demo"])
        self.assertNotIn("bash", command("doctor", "demo"))
        verified = command("doctor", "demo", "--verify")
        self.assertIn("bash", verified)
        self.assertEqual(verified[-3:], ["doctor", "demo", "--verify"])
        self.assertEqual(command("export", "demo")[-4:], ["-m", "xiaqi", "export", "demo"])

    def test_paths_tty_and_no_shell_interpolation(self):
        name = "九路 smoke & (2)"
        line = command("new", name, "--config=xiaqi/configs/small.toml", "--duration", "8.5h")
        self.assertEqual(
            line[-6:], ["new", name, "--config", "/workspace/xiaqi/configs/small.toml", "--duration", "8.5h"]
        )
        self.assertIn("-T", line)
        self.assertNotIn(name, line[line.index("bash") + 2])
        self.assertNotIn("-T", command("resume", name, "--steps", "3", tty=True))
        collect = ["resume", name, "--mode", "collect", "--board-size", "19", "--games", "3"]
        self.assertEqual(command(*collect)[-len(collect):], collect)
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "目录 one.toml"
            config.touch()
            with patch.object(launch, "ROOT", Path(folder) / "other"):
                args = command("new", name, "--config", str(config))
            self.assertIn(f"{config.resolve()}:/tmp/xiaqi-config.toml:ro", args)
            self.assertEqual(args[-1], "/tmp/xiaqi-config.toml")

    def test_local_only_ports_and_exit_code(self):
        with tempfile.TemporaryDirectory() as d, patch.object(launch, "ROOT", Path(d)):
            (Path(d) / "runs" / "demo").mkdir(parents=True)
            for op in ("viewer", "tensorboard"):
                args = command(op, "demo", "--port", "9000")
                self.assertIn("127.0.0.1:9000:9000", args)
                self.assertNotIn("cmake", " ".join(args))
                with self.assertRaises(ValueError):
                    command(op, "../demo")
        with patch.object(subprocess, "Popen") as popen:
            popen.return_value.wait.side_effect = [KeyboardInterrupt, 7]
            self.assertEqual(launch.foreground(["docker"]), 7)
            popen.return_value.kill.assert_not_called()
            popen.return_value.terminate.assert_not_called()
