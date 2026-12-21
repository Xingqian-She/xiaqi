add_library(selfplay selfplay.cpp batching.cpp encoder_cache.cpp resignation.cpp)
target_link_libraries(selfplay PUBLIC model search_move)

if(BUILD_TESTING)
    add_executable(selfplay_test selfplay_test.cpp batching_test.cpp)
    target_link_libraries(selfplay_test PRIVATE selfplay training Catch2::Catch2WithMain)
    catch_discover_tests(selfplay_test TEST_PREFIX "selfplay." PROPERTIES LABELS selfplay ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
