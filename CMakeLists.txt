cmake_minimum_required(VERSION 3.24)
project(xiaqi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    find_package(Catch2 3 CONFIG REQUIRED)
    include(Catch)
endif()

# 这些库只依赖标准库。试用其中一个时无需启动 Python、探测 CUDA 或配置训练系统。
add_subdirectory(src/go_env)
add_subdirectory(src/game_record)
add_subdirectory(src/game_replay)
add_subdirectory(src/mcts)
if(XIAQI_TRY_TARGET AND TARGET "${XIAQI_TRY_TARGET}")
    add_subdirectory(tryout "${XIAQI_TRY_DIR}")
    return()
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE torch_cmake_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
list(PREPEND CMAKE_PREFIX_PATH "${torch_cmake_prefix}")
find_package(Torch CONFIG REQUIRED)

if(BUILD_TESTING)
    add_subdirectory(tests/libtorch)
endif()
add_subdirectory(src/go_observation)
add_subdirectory(src/training_window)
add_subdirectory(src/replay_buffer)
add_subdirectory(src/search_move)
add_subdirectory(src/model)
add_subdirectory(src/selfplay)
add_subdirectory(src/checkpoint)
add_subdirectory(src/training)
add_subdirectory(src/engine)
if(BUILD_TESTING)
    add_subdirectory(xiaqi)
endif()
if(XIAQI_TRY_TARGET)
    add_subdirectory(tryout "${XIAQI_TRY_DIR}")
endif()
