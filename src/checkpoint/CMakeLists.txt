find_package(ZLIB REQUIRED)
add_library(checkpoint checkpoint.cpp)
target_link_libraries(checkpoint PUBLIC model PRIVATE ZLIB::ZLIB)

if(BUILD_TESTING)
    add_executable(checkpoint_test checkpoint_test.cpp)
    target_link_libraries(checkpoint_test PRIVATE checkpoint Catch2::Catch2WithMain)
    catch_discover_tests(checkpoint_test TEST_PREFIX "checkpoint." PROPERTIES LABELS checkpoint ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
