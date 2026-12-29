cmake_minimum_required(VERSION 3.24)
project(decoder_validation LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 只从验证区引入训练项目的库。训练工程本身看不到验证目标。
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory(../.. xiaqi EXCLUDE_FROM_ALL)
add_library(validation_search src/search.cpp src/diagnose.cpp)
target_link_libraries(validation_search PUBLIC engine_runtime)
add_executable(decoder_probe src/main.cpp)
target_link_libraries(decoder_probe PRIVATE validation_search)

find_package(Catch2 3 CONFIG REQUIRED)
enable_testing()
add_executable(validation_test EXCLUDE_FROM_ALL src/search_test.cpp)
target_link_libraries(validation_test PRIVATE validation_search Catch2::Catch2WithMain)
add_test(NAME validation COMMAND validation_test)
