find_package(ZLIB REQUIRED)
add_library(checkpoint checkpoint.cpp)
target_link_libraries(checkpoint PUBLIC model PRIVATE ZLIB::ZLIB)

if(BUILD_TESTING)
    add_executable(checkpoint_test checkpoint_test.cpp)
    target_link_libraries(checkpoint_test PRIVATE checkpoint Catch2::Catch2WithMain)
    # 在构建目录所在的挂载上验证原子发布，容器 /tmp 与宿主共享文件系统的行为可能不同。
    catch_discover_tests(checkpoint_test TEST_PREFIX "checkpoint." PROPERTIES LABELS checkpoint
        ENVIRONMENT "OMP_NUM_THREADS=1" ENVIRONMENT_MODIFICATION "TMPDIR=set:${CMAKE_CURRENT_BINARY_DIR}")
endif()
