add_library(game_record game_record.cpp)
target_include_directories(game_record PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(game_record PUBLIC go_env)

if(BUILD_TESTING)
    add_executable(game_record_test game_record_test.cpp)
    target_link_libraries(game_record_test PRIVATE game_record Catch2::Catch2WithMain)
    catch_discover_tests(game_record_test TEST_PREFIX "game_record." PROPERTIES LABELS game_record)
endif()
