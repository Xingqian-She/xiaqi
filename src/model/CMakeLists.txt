add_library(model rotary.cpp attention.cpp encoder.cpp decoder.cpp policy.cpp model.cpp)
target_include_directories(model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(model PUBLIC go_observation)

if(BUILD_TESTING)
    add_executable(model_test encoder_test.cpp decoder_test.cpp rotary_test.cpp policy_test.cpp)
    target_link_libraries(model_test PRIVATE model training_window Catch2::Catch2WithMain)
    catch_discover_tests(model_test TEST_PREFIX "model." PROPERTIES LABELS model ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
