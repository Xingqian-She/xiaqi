"""用临时 CMake 项目验证开发镜像中的 Torch 诊断，不复用项目的构建缓存。"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PROJECT = """\
cmake_minimum_required(VERSION 3.24)
project(${PROBE_PROJECT} LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Torch CONFIG REQUIRED)
if(CHECK_FAILURE)
    append_torchlib_if_found(xiaqi_missing_probe)
    message(FATAL_ERROR "xiaqi failure probe")
endif()
"""


class CMakeDiagnosticsTest(unittest.TestCase):
    def test_torch_messages(self) -> None:
        """检查默认配置、详细重配和故意失败的配置，区分普通输出与警告。"""
        # CTest 指向主项目实际加载的包。单独运行时按项目的默认方式查找。
        torch_dir = os.getenv("Torch_DIR")
        if not torch_dir:
            from torch.utils import cmake_prefix_path

            torch_dir = str(Path(cmake_prefix_path, "Torch"))

        env = os.environ.copy()
        for key in ("CUDAARCHS", "TORCH_CUDA_ARCH_LIST"):
            env.pop(key, None)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "CMakeLists.txt").write_text(PROJECT, encoding="utf8")

            def configure(*args: str, project: str = "xiaqi") -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["cmake", "-S", ".", "-B", "build", "-G", "Ninja",
                     f"-DTorch_DIR={torch_dir}", f"-DPROBE_PROJECT={project}", *args],
                    cwd=folder, env=env, text=True, capture_output=True,
                )

            arch = "CMAKE_CUDA_ARCHITECTURES"
            kineto = "library kineto not found."
            normal = configure()
            self.assertEqual(normal.returncode, 0, normal.stderr)
            self.assertIn("Added CUDA NVCC flags", normal.stdout)
            for message in (arch, kineto):
                self.assertNotIn(message, normal.stdout + normal.stderr)

            verbose = configure("--log-level=VERBOSE")
            self.assertEqual(verbose.returncode, 0, verbose.stderr)
            for message in (arch, kineto):
                self.assertIn(message, verbose.stdout)
                self.assertNotIn(message, verbose.stderr)

            failure = configure("-DCMAKE_CUDA_ARCHITECTURES=80", "-DCHECK_FAILURE=ON")
            self.assertNotEqual(failure.returncode, 0)
            self.assertRegex(failure.stderr, r"CMake Warning at .*/cuda\.cmake:")
            self.assertRegex(failure.stderr, r"CMake Warning at .*/TorchConfig\.cmake:")
            self.assertIn(arch, failure.stderr)
            self.assertIn("library xiaqi_missing_probe not found.", failure.stderr)
            self.assertIn("xiaqi failure probe", failure.stderr)
            self.assertNotIn(kineto, failure.stdout + failure.stderr)

            other = configure("--fresh", project="other")
            self.assertEqual(other.returncode, 0, other.stderr)
            self.assertIn(arch, other.stderr)
            self.assertIn(kineto, other.stderr)


if __name__ == "__main__":
    unittest.main()
