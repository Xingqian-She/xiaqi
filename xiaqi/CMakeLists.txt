# CTest 保留按职责挑选的标签。每个测试也可用 python -m unittest <模块> 单独运行。
function(add_python_test label name suite)
    set(environment "OMP_NUM_THREADS=1;XIAQI_ENGINE=$<TARGET_FILE:xiaqi_engine>")
    set(timeout 240)
    if(label STREQUAL "observation")
        set(timeout 180)
    else()
        list(APPEND environment "XIAQI_TEST_DRIVER=$<TARGET_FILE:engine_test_driver>")
    endif()
    if(NOT label STREQUAL "engine")
        list(APPEND environment "XIAQI_REPLAY=$<TARGET_FILE:xiaqi_replay>")
    endif()
    add_test(NAME ${label}.${name} COMMAND "${Python3_EXECUTABLE}" -m unittest ${suite})
    set_tests_properties(${label}.${name} PROPERTIES LABELS ${label} TIMEOUT ${timeout}
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" ENVIRONMENT "${environment}")
endfunction()

foreach(suite IN ITEMS
        launch_test tryout.runner_test
        xiaqi.plan_test xiaqi.resignation_test xiaqi.experiment.config_test xiaqi.database.store_test
        xiaqi.runtime.budget_test xiaqi.runtime.position_test xiaqi.runtime.train_test
        xiaqi.runtime.refill_test xiaqi.runtime.lifecycle_test)
    add_python_test(engine ${suite} ${suite})
endforeach()

add_python_test(collection collection xiaqi.runtime.collection_test)
add_python_test(collection board_size xiaqi.runtime.board_size_test)
add_python_test(collection plan xiaqi.runtime.scheduler_test)
add_python_test(collection evaluation xiaqi.evaluate_test)
add_python_test(collection benchmark xiaqi.benchmark_test)
add_python_test(collection throughput xiaqi.throughput_test)

foreach(suite IN ITEMS engine.replay_test viewer.viewer_test metrics.writer_test)
    add_python_test(observation ${suite} xiaqi.${suite})
endforeach()
