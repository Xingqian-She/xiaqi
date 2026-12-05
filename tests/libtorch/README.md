# LibTorch 构建验证

两个 CTest 用例用同一个 C++ 函数在 CPU 和 CUDA 上创建带梯度的叶张量。输入 `[1, 2, 3]` 的平方和应为 `14`，梯度应为 `[2, 4, 6]`。CUDA 用例要求设备可用，并检查结果和梯度所在的设备。 [测试实现](libtorch_smoke_test.cpp) · [CMake 目标](CMakeLists.txt)

完成[容器和构建配置](../../README.md#构建和测试)后可以单独运行这两个用例。

```sh
docker compose run --rm -T dev cmake --build build --target libtorch_smoke_test --parallel 2
docker compose run --rm -T dev ctest --test-dir build -L libtorch --output-on-failure
```
