add_executable(libtorch_smoke_test libtorch_smoke_test.cpp)
target_link_libraries(libtorch_smoke_test PRIVATE ${TORCH_LIBRARIES} Catch2::Catch2WithMain)
catch_discover_tests(libtorch_smoke_test TEST_PREFIX "libtorch." PROPERTIES LABELS libtorch)
