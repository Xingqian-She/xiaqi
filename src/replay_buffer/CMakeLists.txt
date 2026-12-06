add_library(replay_buffer replay_buffer.cpp)
target_include_directories(replay_buffer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(replay_buffer PUBLIC training_window)

if(BUILD_TESTING)
    add_executable(replay_buffer_test replay_buffer_test.cpp)
    target_link_libraries(replay_buffer_test PRIVATE replay_buffer Catch2::Catch2WithMain)
    catch_discover_tests(replay_buffer_test TEST_PREFIX "replay_buffer." PROPERTIES LABELS replay_buffer)
endif()
