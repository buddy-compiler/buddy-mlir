# BGE-Reranker-v2-M3 cross-encoder.
include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_BGE_RERANKER_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
  CACHE FILEPATH "BGE-Reranker variant spec JSON, e.g. specs/f32.json")
set(BUDDY_BGE_RERANKER_MODEL_PATH "" CACHE PATH
  "Local HuggingFace BAAI/bge-reranker-v2-m3 snapshot dir")

file(READ "${BUDDY_BGE_RERANKER_SPEC}" spec_json)
string(JSON use_cblas ERROR_VARIABLE no_key GET "${spec_json}" x86_cblas)
string(JSON variant GET "${spec_json}" variant)
if(variant STREQUAL "f16")
  string(JSON threads GET "${spec_json}" num_threads)
  set(transforms "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform")
  set(kernel_options
    NUM_THREADS "${threads}"
    LOWER_SCRIPT "${BUDDY_CODEGEN_DIR}/lower_encoder.py"
    IMPORT_DEPS "${BUDDY_CODEGEN_DIR}/gen_config.py"
      "${transforms}/pack_decode_weights.py")
elseif(use_cblas AND NOT no_key)
  find_path(cblas_include cblas.h REQUIRED)
  find_library(cblas_library NAMES openblas REQUIRED)
  set(kernel_options
    LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_x86.sh"
    KERNEL_SRCS "${CMAKE_SOURCE_DIR}/runtime/blas/BuddyCBlas.c"
    KERNEL_LIBRARIES "${cblas_library}"
    KERNEL_INCLUDE_DIRS "${cblas_include}")
endif()

buddy_add_model(
  ${kernel_options}
  NAME bge_reranker
  MODEL_KIND single_forward
  SPEC "${BUDDY_BGE_RERANKER_SPEC}"
  RUNNER_HDR include/buddy/runtime/models/BgeRerankerRunner.h
  RUNNER_SRC BgeRerankerRunner.cpp
  RUNNER_PLUGIN_SRC BgeRerankerRunnerPlugin.cpp
  LOCAL_MODEL "${BUDDY_BGE_RERANKER_MODEL_PATH}"
  LOCAL_MODEL_ENV BGE_RERANKER_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_bge_reranker.py"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_bge_reranker_manifest.py"
  MODEL_SO_NAME bge_reranker_model.so
  ASSET_FILES
    "${BUDDY_BGE_RERANKER_MODEL_PATH}/tokenizer.json"
)

target_include_directories(buddy_models_bge_reranker PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../bge_m3/include")
