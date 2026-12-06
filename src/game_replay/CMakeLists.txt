add_library(game_replay game_replay.cpp)
target_include_directories(game_replay PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(game_replay PUBLIC game_record)

if(BUILD_TESTING)
    add_executable(game_replay_test game_replay_test.cpp)
    target_link_libraries(game_replay_test PRIVATE game_replay Catch2::Catch2WithMain)
    catch_discover_tests(game_replay_test TEST_PREFIX "game_replay." PROPERTIES LABELS game_replay)
endif()
