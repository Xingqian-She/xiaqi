add_library(training_window training_window.cpp)
target_include_directories(training_window PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(training_window PUBLIC game_replay go_observation)

if(BUILD_TESTING)
    add_executable(training_window_test training_window_test.cpp)
    target_link_libraries(training_window_test PRIVATE training_window Catch2::Catch2WithMain)
    catch_discover_tests(training_window_test TEST_PREFIX "training_window." PROPERTIES LABELS training_window)
endif()
