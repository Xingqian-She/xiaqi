find_package(nlohmann_json CONFIG REQUIRED)
find_package(Threads REQUIRED)
add_library(game_json game_json.cpp)
target_link_libraries(game_json PUBLIC game_record nlohmann_json::nlohmann_json)
add_executable(xiaqi_replay replay_main.cpp)
target_link_libraries(xiaqi_replay PRIVATE game_json game_replay)
add_library(engine_runtime protocol.cpp value_probe.cpp settings.cpp session.cpp server.cpp)
target_link_libraries(engine_runtime PUBLIC training selfplay game_json Threads::Threads)
add_executable(xiaqi_engine main.cpp)
target_link_libraries(xiaqi_engine PRIVATE engine_runtime)

if(BUILD_TESTING)
    add_executable(engine_settings_test settings_test.cpp)
    target_link_libraries(engine_settings_test PRIVATE engine_runtime Catch2::Catch2WithMain)
    catch_discover_tests(engine_settings_test TEST_PREFIX "engine." PROPERTIES LABELS engine)

    add_executable(engine_test_driver test_driver.cpp)
    target_link_libraries(engine_test_driver PRIVATE engine_runtime)
    foreach(suite IN ITEMS launch_test xiaqi.schedule_test xiaqi.plan_test src.engine.protocol_test src.engine.joint_train_test
                           src.engine.multi_selfplay_test xiaqi.experiment_test
                           xiaqi.database.store_test xiaqi.pool_test xiaqi.run_test xiaqi.resignation_test)
        add_test(NAME engine.${suite} COMMAND "${Python3_EXECUTABLE}" -m unittest ${suite})
        set_tests_properties(engine.${suite} PROPERTIES LABELS engine WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            ENVIRONMENT "OMP_NUM_THREADS=1;XIAQI_ENGINE=$<TARGET_FILE:xiaqi_engine>;XIAQI_TEST_DRIVER=$<TARGET_FILE:engine_test_driver>"
            TIMEOUT 240)
    endforeach()
    add_test(NAME collection.collection COMMAND "${Python3_EXECUTABLE}" -m unittest xiaqi.collection_test)
    add_test(NAME collection.board_size COMMAND "${Python3_EXECUTABLE}" -m unittest xiaqi.board_size_test)
    add_test(NAME collection.plan COMMAND "${Python3_EXECUTABLE}" -m unittest xiaqi.plan_run_test)
    add_test(NAME collection.evaluation COMMAND "${Python3_EXECUTABLE}" -m unittest xiaqi.evaluate_test)
    foreach(suite IN ITEMS replay_test viewer.viewer_test metrics.writer_test)
        add_test(NAME observation.${suite} COMMAND "${Python3_EXECUTABLE}" -m unittest xiaqi.${suite})
        set_tests_properties(observation.${suite} PROPERTIES LABELS observation WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            ENVIRONMENT "OMP_NUM_THREADS=1;XIAQI_ENGINE=$<TARGET_FILE:xiaqi_engine>;XIAQI_REPLAY=$<TARGET_FILE:xiaqi_replay>"
            TIMEOUT 180)
    endforeach()
    set_tests_properties(collection.collection collection.board_size collection.plan collection.evaluation PROPERTIES LABELS collection WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        ENVIRONMENT "OMP_NUM_THREADS=1;XIAQI_ENGINE=$<TARGET_FILE:xiaqi_engine>;XIAQI_TEST_DRIVER=$<TARGET_FILE:engine_test_driver>;XIAQI_REPLAY=$<TARGET_FILE:xiaqi_replay>"
        TIMEOUT 240)
endif()
