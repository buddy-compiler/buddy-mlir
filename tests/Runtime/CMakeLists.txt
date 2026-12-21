add_subdirectory(core)
add_subdirectory(llm)

_add_test_executable(buddy-paddleocr-kv-test PaddleocrKvTest.cpp)
target_include_directories(buddy-paddleocr-kv-test PRIVATE
  ${BUDDY_SOURCE_DIR}/models/paddleocr
  ${BUDDY_SOURCE_DIR}/frontend/Interfaces)
