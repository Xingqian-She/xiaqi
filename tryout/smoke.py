"""宿主上用 python -m unittest tryout.smoke 验收真实的隔离环境，需要 Docker。"""

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .runner import EXAMPLES, ROOT


def probe(*args, stdin="", timeout=240):
    return subprocess.run([sys.executable, str(ROOT / "launch.py"), "try", *args], input=stdin,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


class ExampleSmoke(unittest.TestCase):
    def test_every_example_runs_as_a_caller(self):
        # 冷缓存编译可能很久。运行期限交给试用容器，数学预期由各模块的独立测试核对。
        for name in EXAMPLES:
            with self.subTest(example=name):
                result = probe(name, timeout=None)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip(), result.stderr)


class DockerSmoke(unittest.TestCase):
    def test_files_and_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "读取 文件.py"
            data = Path(folder) / "九路, 1.txt"
            data.write_text("frozen")
            data.with_name("secret").touch()
            source.write_text("""
import os
from pathlib import Path
p = next(Path('/input').iterdir())
assert p.read_text() == 'frozen' and not p.with_name('secret').exists()
for path in ('/workspace/runs', '/project/runs', '/cache', '/project/.git', '/var/run/docker.sock'):
    assert not Path(path).exists()
assert os.getenv('XIAQI_RUNS_DIR') == '/tmp/runs'
assert Path.cwd() == Path('/tmp') and os.getenv('HOME') == '/tmp'
assert os.getenv('NVIDIA_VISIBLE_DEVICES') == 'void'
assert not any(p.name != 'lo' for p in Path('/sys/class/net').iterdir())
try:
    p.write_text('changed')
except OSError:
    print(input())
else:
    raise AssertionError('writable input')
""", encoding="utf-8")
            result = probe("python", "--file", str(source), "--input", str(data), stdin="ok\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "ok")
            self.assertEqual(data.read_text(), "frozen")

    def test_runtime_error_timeout_and_retry(self):
        error = probe("python", "--file", "-", stdin="raise ValueError('diagnostic')")
        self.assertNotEqual(error.returncode, 0)
        self.assertIn("ValueError: diagnostic", error.stderr)
        expired = probe("python", "--file", "-", "--timeout", "2", stdin="import time; time.sleep(60)")
        self.assertEqual(expired.returncode, 124, expired.stderr)
        done = probe("python", "--file", "-", stdin="import sys; print(repr(sys.stdin.read()))")
        self.assertEqual(done.stdout.strip(), "''", done.stderr)

    def test_two_explicit_inputs_for_cpp_and_no_other_mounts(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "left", Path(folder) / "right"
            first.write_text("17")
            second.write_text("25")
            code = r"""
#include <filesystem>
#include <fstream>
#include <iostream>
#include "go_env/go_env.h"
int main() {
    int a, b;
    if (!(std::ifstream("/input/left") >> a && std::ifstream("/input/right") >> b)) return 2;
    if (std::ofstream("/input/right", std::ios::app)) return 3;
    for (auto path : {"/project/src", "/cache", "/workspace/runs", "/var/run/docker.sock"})
        if (std::filesystem::exists(path)) return 4;
    std::cout << *xiaqi::kBoard9.format_gtp_vertex(a + b);
}
"""
            out = probe("game_record", "--file", "-", "--input", str(first), "--input", str(second), stdin=code)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout, "G5")
            self.assertEqual(second.read_text(), "25")

    def test_rebuild_and_failure_with_same_source_path(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "棋 盘.cpp"
            for text in ("first", "again"):
                source.write_text(f'#include <iostream>\nint main(){{std::cout << "{text}";}}\n')
                os.utime(source, (1_700_000_000, 1_700_000_000))
                result = probe("go_env", "--file", str(source))
                self.assertEqual(result.stdout, text, result.stderr)
            for broken in ('#include "missing.hpp"', 'extern void missing(); int main(){ missing(); }'):
                source.write_text(broken)
                result = probe("go_env", "--file", str(source))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("missing", result.stderr)
                self.assertFalse(result.stdout)

    def test_light_trial_does_not_discard_compiled_torch_libraries(self):
        for name in ("go_observation", "mcts", "go_observation"):
            result = probe(name, "--file", "-", stdin="int main() {}")
            self.assertEqual(result.returncode, 0, result.stderr)
        # 最后一次只应编译临时代码并链接。切换到轻量库后不能丢掉之前的 Ninja 记录。
        self.assertNotIn("src/go_observation/CMakeFiles/", result.stderr)

    def test_concurrent_jobs(self):
        def call(number):
            return probe("mcts", "--file", "-", stdin=f'int main(){{return {number};}}')

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual([p.returncode for p in pool.map(call, (22, 33))], [22, 33])
