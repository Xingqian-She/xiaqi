add_library(selfplay selfplay.cpp batching.cpp encoder_cache.cpp resignation.cpp)
target_link_libraries(selfplay PUBLIC search_inference search_move)

if(BUILD_TESTING)
    add_executable(selfplay_test selfplay_test.cpp batching_test.cpp)
    target_link_libraries(selfplay_test PRIVATE selfplay training Catch2::Catch2WithMain)
    catch_discover_tests(selfplay_test TEST_PREFIX "selfplay." PROPERTIES LABELS selfplay ENVIRONMENT "OMP_NUM_THREADS=1")

    # 正式规格同时写满 32 盘的分支和编码额度，按需单独构建、运行，避免和日常 CUDA 测试争用显存。
    add_executable(latent_load_test EXCLUDE_FROM_ALL latent_load_test.cpp)
    target_link_libraries(latent_load_test PRIVATE selfplay training Catch2::Catch2WithMain)
endif()
