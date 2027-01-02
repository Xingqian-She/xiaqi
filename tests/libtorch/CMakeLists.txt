add_executable(libtorch_smoke_test libtorch_smoke_test.cpp)
target_link_libraries(libtorch_smoke_test PRIVATE ${TORCH_LIBRARIES} Catch2::Catch2WithMain)
catch_discover_tests(libtorch_smoke_test TEST_PREFIX "libtorch." PROPERTIES LABELS libtorch)

add_test(NAME libtorch.cmake_diagnostics
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake_diagnostics_test.py")
set_tests_properties(libtorch.cmake_diagnostics PROPERTIES LABELS libtorch TIMEOUT 120
    ENVIRONMENT "Torch_DIR=${Torch_DIR}")
