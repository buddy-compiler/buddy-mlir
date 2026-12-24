include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_SMOLVLM2_SPEC "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
    CACHE FILEPATH "SmolVLM2 single-image forward spec")
set(BUDDY_SMOLVLM2_MODEL_PATH "" CACHE PATH "Local SmolVLM2-500M snapshot")
# The stage list depends on short_seq_len, even when the spec path is unchanged.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${BUDDY_SMOLVLM2_SPEC}")
file(READ "${BUDDY_SMOLVLM2_SPEC}" _spec)
string(JSON _threads GET "${_spec}" num_threads)
string(JSON _ime GET "${_spec}" ime)
if(_ime AND NOT BUDDY_RISCV_ENABLE_ZFH_ZVFH)
  message(FATAL_ERROR "SmolVLM2 IME requires BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON")
endif()
if(NOT EXISTS "${BUDDY_SMOLVLM2_MODEL_PATH}/model.safetensors")
  message(FATAL_ERROR "Set BUDDY_SMOLVLM2_MODEL_PATH to a SmolVLM2-500M snapshot")
endif()
file(GLOB _inputs CONFIGURE_DEPENDS
  "${BUDDY_SMOLVLM2_MODEL_PATH}/*.json"
  "${BUDDY_SMOLVLM2_MODEL_PATH}/*.safetensors")

set(_stages vision text decode)
string(JSON _short ERROR_VARIABLE _err GET "${_spec}" short_seq_len)
if(NOT _err)
  list(APPEND _stages text_short decode_short)
endif()

# The cross compiler needs the dependency loader source, not a host archive.
if(IS_RVV_CROSSCOMPILE)
  set(_deps_src "${BUDDY_SOURCE_DIR}/runtime/core/RaxDependenciesHandle.cpp")
else()
  set(_deps_lib buddy_runtime_rax_dependencies)
endif()

buddy_add_model(
  NAME smolvlm2
  MODEL_KIND single_forward
  SPEC "${BUDDY_SMOLVLM2_SPEC}"
  NUM_THREADS "${_threads}"
  RUNNER_SRC SmolVLM2Runner.cpp
  EXTRA_SRCS SmolVLM2Runtime.cpp ${_deps_src}
  RUNTIME_LINK_LIBS ${_deps_lib}
  RUNNER_PLUGIN_SRC SmolVLM2RunnerPlugin.cpp
  RUNNER_HDR include/buddy/runtime/models/SmolVLM2Runner.h
  LOCAL_MODEL "${BUDDY_SMOLVLM2_MODEL_PATH}"
  LOCAL_MODEL_ENV SMOLVLM2_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_smolvlm2.py"
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_smolvlm2_manifest.py"
  MODEL_SO_NAME smolvlm2_model.so
  SINGLE_FORWARD_STAGES ${_stages}
  LOWER_ENV "BUDDY_SMOLVLM2_SPEC=${BUDDY_SMOLVLM2_SPEC}"
  IMPORT_ABI forward_abi.json
  IMPORT_DEPS ${_inputs}
    "${CMAKE_SOURCE_DIR}/tools/buddy-codegen/gen_config.py"
    "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/pack_decode_weights.py"
  ASSET_FILES "${BUDDY_SMOLVLM2_MODEL_PATH}/tokenizer.json"
)
