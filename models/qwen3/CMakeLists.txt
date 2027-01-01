include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)
include(ProcessorCount)

ProcessorCount(_BUDDY_QWEN3_DEFAULT_COMPILE_JOBS)
if(_BUDDY_QWEN3_DEFAULT_COMPILE_JOBS EQUAL 0)
  set(_BUDDY_QWEN3_DEFAULT_COMPILE_JOBS 1)
endif()

set(BUDDY_QWEN3_SPEC "${CMAKE_CURRENT_SOURCE_DIR}/specs/f16.json"
    CACHE FILEPATH "Qwen3 buddy-codegen specification")
set(BUDDY_QWEN3_COMPILE_JOBS "${_BUDDY_QWEN3_DEFAULT_COMPILE_JOBS}"
    CACHE STRING "Parallel MLIR→.o jobs when using compile_pipeline.py")
set(BUDDY_QWEN3_LOCAL_MODEL "" CACHE PATH "Local Qwen3 HuggingFace checkpoint")
set(BUDDY_QWEN3_HF_CONFIG "" CACHE FILEPATH "Qwen3 HuggingFace config.json")
set(QWEN3_MLIR_DIR "" CACHE PATH "Optional pre-generated Qwen3 MLIR")
set(QWEN3_BUILD_DIR "" CACHE PATH "Optional precompiled Qwen3 objects")

buddy_add_model(
  NAME qwen3
  SPEC "${BUDDY_QWEN3_SPEC}"
  RUNNER_SRC Qwen3Runner.cpp
  RUNNER_PLUGIN_SRC Qwen3RunnerPlugin.cpp
  RUNNER_HDR include/buddy/runtime/models/Qwen3Runner.h
  HF_CONFIG "${BUDDY_QWEN3_HF_CONFIG}"
  LOCAL_MODEL "${BUDDY_QWEN3_LOCAL_MODEL}"
  LOCAL_MODEL_ENV QWEN3_MODEL_PATH
  BUILD_DIR "${QWEN3_BUILD_DIR}"
  MLIR_DIR "${QWEN3_MLIR_DIR}"
  COMPILE_JOBS "${BUDDY_QWEN3_COMPILE_JOBS}"
  ASSET_FILES "${CMAKE_SOURCE_DIR}/examples/BuddyQwen3/vocab.txt"
)
