add_library(training loss.cpp step.cpp adamw_state.cpp trainer.cpp)
target_link_libraries(training PUBLIC model replay_buffer checkpoint)

if(BUILD_TESTING)
    add_executable(training_test loss_test.cpp trainer_test.cpp joint_step_test.cpp adamw_state_test.cpp trainer_checkpoint_test.cpp)
    target_link_libraries(training_test PRIVATE training Catch2::Catch2WithMain)
    catch_discover_tests(training_test TEST_PREFIX "training." PROPERTIES LABELS training ENVIRONMENT "OMP_NUM_THREADS=1")

    add_executable(training_cuda_test training_cuda_test.cpp)
    target_link_libraries(training_cuda_test PRIVATE training Catch2::Catch2WithMain)
    catch_discover_tests(training_cuda_test TEST_PREFIX "training_cuda." PROPERTIES LABELS training_cuda ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
