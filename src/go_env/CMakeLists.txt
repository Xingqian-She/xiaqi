add_library(go_env go_action.cpp go_env.cpp)
target_include_directories(go_env PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(go_env PUBLIC cxx_std_20)

if(BUILD_TESTING)
    add_executable(go_env_test go_action_test.cpp go_env_test.cpp)
    target_link_libraries(go_env_test PRIVATE go_env Catch2::Catch2WithMain)
    catch_discover_tests(go_env_test TEST_PREFIX "go_env." PROPERTIES LABELS go_env)
endif()
