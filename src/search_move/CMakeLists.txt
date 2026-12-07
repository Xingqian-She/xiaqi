add_library(search_move search_move.cpp)
target_include_directories(search_move PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(search_move PUBLIC mcts game_record go_observation)

if(BUILD_TESTING)
    add_executable(search_move_test search_move_test.cpp selfplay_search_test.cpp)
    target_link_libraries(search_move_test PRIVATE search_move game_replay training_window Catch2::Catch2WithMain)
    catch_discover_tests(search_move_test TEST_PREFIX "search_move." PROPERTIES LABELS search_move)
endif()
