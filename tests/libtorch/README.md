# LibTorch 构建验证

两个 CTest 用例用同一个 C++ 函数在 CPU 和 CUDA 上创建带梯度的叶张量。输入 `[1, 2, 3]` 的平方和应为 `14`，梯度应为 `[2, 4, 6]`。CUDA 用例要求设备可用，并检查结果和梯度所在的设备。 [测试实现](libtorch_smoke_test.cpp) · [CMake 目标](CMakeLists.txt)

完成[容器和构建配置](../../README.md#构建和测试)后，可以一起运行这两个用例和下方的构建诊断测试。

```sh
docker compose run --rm -T dev cmake --build build --target libtorch_smoke_test --parallel 2
docker compose run --rm -T dev ctest --test-dir build -L libtorch --output-on-failure
```

## CMake 构建提示

在临时目录重新配置一次就能看到详细提示。容器退出时自动清理，不改工作区的 `build/`。

```sh
docker compose run --rm -T dev cmake -S . -B /tmp/xiaqi-check -G Ninja -DCMAKE_BUILD_TYPE=Release --log-level=VERBOSE
```

[开发镜像](../../docker/Dockerfile)只对已核对的 PyTorch 脚本应用[日志级别补丁](../../docker/torch-cmake.patch)。它只在 `xiaqi` 项目内改变两条消息的级别。

- **显卡架构。** CMake 启用 CUDA 时会把编译器默认架构写进缓存。补丁中的 `75` 用于识别当前 nvcc 的默认值，PyTorch 仍自行选择目标。核对本机时看 `Autodetected CUDA architecture(s)` 和 `Added CUDA NVCC flags`。手动指定架构时保留警告。
- **Kineto。** 当前引擎使用 PyTorch 共享库，无需单独链接 Kineto。补丁保留库查找，只把找不到 `kineto` 时的提示改为详细输出。其他库缺失仍然报警。

[诊断测试](cmake_diagnostics_test.py)在临时项目中检查默认输出和详细输出，再主动指定架构、查找不存在的库并触发配置失败，核对两条警告和非零退出码。另用不同的项目名验证原始警告仍然可见。

升级 PyTorch 时，若版本或任一脚本的校验值不符，镜像会保留两份原始脚本并提示复核。先对照上游代码和详细输出，移除上游已解决的部分，再更新补丁、校验值与测试。

要恢复上游原始警告和调用栈，可移除 Dockerfile 中挂载 `torch-cmake.patch` 的整个 `RUN` 步骤并重新构建镜像。此时诊断测试会报告输出与上述约定不同。
