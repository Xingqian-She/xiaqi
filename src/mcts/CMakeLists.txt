add_library(mcts search_tree.cpp score_utility.cpp)
target_include_directories(mcts PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(mcts PUBLIC go_env)

if(BUILD_TESTING)
    add_executable(mcts_test search_tree_test.cpp)
    target_link_libraries(mcts_test PRIVATE mcts Catch2::Catch2WithMain)
    catch_discover_tests(mcts_test TEST_PREFIX "mcts." PROPERTIES LABELS mcts)
endif()
