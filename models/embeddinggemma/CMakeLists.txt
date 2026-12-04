# EmbeddingGemma (google/embeddinggemma-300m) sentence embedding integration.
#
# single_forward model. The compiled kernel is the SentenceTransformer pipeline
# (Gemma3TextModel -> mean pooling -> Dense(768->3072) -> Dense(3072->768) ->
# L2 normalize) traced as a single AOT graph (307,581,953 f32 weights).

include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_EMBEDDINGGEMMA_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
  CACHE FILEPATH "EmbeddingGemma variant spec JSON, e.g. specs/f32.json")
set(BUDDY_EMBEDDINGGEMMA_MODEL_PATH "" CACHE PATH
  "Local HuggingFace google/embeddinggemma-300m snapshot dir")
if(NOT EXISTS "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/tokenizer.json")
  message(FATAL_ERROR
    "EmbeddingGemma requires BUDDY_EMBEDDINGGEMMA_MODEL_PATH to point to a local model containing tokenizer.json")
endif()

file(READ "${BUDDY_EMBEDDINGGEMMA_SPEC}" _embeddinggemma_spec)
string(JSON _embeddinggemma_variant GET "${_embeddinggemma_spec}" variant)
string(JSON _embeddinggemma_num_threads ERROR_VARIABLE _embeddinggemma_threads_error
  GET "${_embeddinggemma_spec}" num_threads)
if(_embeddinggemma_threads_error)
  set(_embeddinggemma_num_threads 1)
else()
  string(JSON _embeddinggemma_threads_type TYPE "${_embeddinggemma_spec}" num_threads)
  if(NOT _embeddinggemma_threads_type STREQUAL "NUMBER" OR
     NOT _embeddinggemma_num_threads MATCHES "^[1-9][0-9]*$" OR
     _embeddinggemma_num_threads GREATER 2147483647)
    message(FATAL_ERROR "EmbeddingGemma num_threads must be a positive 32-bit integer")
  endif()
endif()

set(_embeddinggemma_manifest_script
  "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_embeddinggemma_manifest.py")
file(GLOB_RECURSE _embeddinggemma_model_files FOLLOW_SYMLINKS CONFIGURE_DEPENDS
  "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/*.json"
  "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/*.safetensors"
  "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/*.bin"
  "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/*.model")
set(_embeddinggemma_import_extra_deps
  "${_embeddinggemma_manifest_script}" ${_embeddinggemma_model_files})
set(_embeddinggemma_import_extra_outputs)
if(_embeddinggemma_variant STREQUAL "fp16_comp3")
  if(NOT IS_RVV_CROSSCOMPILE AND NOT HAVE_LOCAL_RVV)
    message(FATAL_ERROR "EmbeddingGemma fp16_comp3 requires a RISC-V build")
  endif()
  if(NOT "${BUDDY_RISCV_VLEN}" STREQUAL "1024")
    message(FATAL_ERROR "EmbeddingGemma fp16_comp3 requires BUDDY_RISCV_VLEN=1024")
  endif()
  if(NOT BUDDY_RISCV_ENABLE_ZFH_ZVFH)
    message(FATAL_ERROR "EmbeddingGemma fp16_comp3 requires BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON")
  endif()
  list(APPEND _embeddinggemma_import_extra_deps
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/embeddinggemma_ime.py"
    "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/a100_mma.py"
    "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/graph_rewriter.py"
    "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/kernel_builder.py"
    "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/rmsnorm.py")
  list(APPEND _embeddinggemma_import_extra_outputs
    "${CMAKE_CURRENT_BINARY_DIR}/embeddinggemma_ime.mlir")
endif()

buddy_add_model(
  NAME embeddinggemma
  MODEL_KIND single_forward
  SPEC "${BUDDY_EMBEDDINGGEMMA_SPEC}"
  NUM_THREADS "${_embeddinggemma_num_threads}"
  RUNNER_SRC EmbeddinggemmaRunner.cpp
  RUNNER_PLUGIN_SRC EmbeddinggemmaRunnerPlugin.cpp
  RUNNER_HDR include/buddy/runtime/models/EmbeddinggemmaRunner.h
  LOCAL_MODEL "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}"
  LOCAL_MODEL_ENV EMBEDDINGGEMMA_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_embeddinggemma.py"
  IMPORT_EXTRA_DEPS ${_embeddinggemma_import_extra_deps}
  IMPORT_EXTRA_OUTPUTS ${_embeddinggemma_import_extra_outputs}
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  MANIFEST_SCRIPT "${_embeddinggemma_manifest_script}"
  MODEL_SO_NAME embeddinggemma_model.so
  ASSET_FILES
    "${BUDDY_EMBEDDINGGEMMA_MODEL_PATH}/tokenizer.json"
)
