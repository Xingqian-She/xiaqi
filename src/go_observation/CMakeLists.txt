add_library(go_observation root_observation.cpp)
target_include_directories(go_observation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(go_observation PUBLIC go_env ${TORCH_LIBRARIES})

if(BUILD_TESTING)
    add_executable(root_observation_test root_observation_test.cpp)
    target_link_libraries(root_observation_test PRIVATE go_observation Catch2::Catch2WithMain)
    catch_discover_tests(root_observation_test TEST_PREFIX "go_observation." PROPERTIES LABELS go_observation)
endif()
