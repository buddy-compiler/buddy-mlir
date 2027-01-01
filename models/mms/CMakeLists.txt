# facebook/mms-tts-eng: static neural stages with variable-length alignment.
include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_MMS_SPEC "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
  CACHE FILEPATH "MMS variant spec JSON")
set(BUDDY_MMS_MODEL_PATH "" CACHE PATH "Local facebook/mms-tts-eng snapshot")

file(READ "${BUDDY_MMS_SPEC}" _spec)
# A packaged manifest must describe the static shapes compiled into this
# runner, even when a different (but otherwise valid) spec was selected.
set(_dimensions "")
foreach(_key max_seq_len max_tokens flow_window speech_window
             encoder_params duration_params flow_params)
  string(JSON _value GET "${_spec}" "${_key}")
  if(NOT _value MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "MMS ${_key} must be a positive integer")
  endif()
  string(APPEND _dimensions "inline constexpr std::size_t ${_key} = ${_value};\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/MMSConfig.h"
  CONTENT "#pragma once
#include <cstddef>
namespace buddy::runtime::mms {
@_dimensions@}
" @ONLY)
string(JSON _threads GET "${_spec}" num_threads)
if(NOT _threads MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "MMS num_threads must be a positive integer")
endif()

# Track the selected path as well as the files. A replacement checkpoint
# can be older than the import stamp, including when clearing a local path.
set(_checkpoint "${CMAKE_CURRENT_BINARY_DIR}/checkpoint.txt")
file(CONFIGURE OUTPUT "${_checkpoint}" CONTENT "@BUDDY_MMS_MODEL_PATH@\n" @ONLY)
set(_inputs "${_checkpoint}")
if(BUDDY_MMS_MODEL_PATH)
  list(APPEND _inputs "${BUDDY_MMS_MODEL_PATH}/vocab.json")
endif()

set(_codegen "${CMAKE_CURRENT_SOURCE_DIR}/codegen")
set(_stages encoder duration flow speech vocoder)
buddy_add_model(
  NAME mms
  MODEL_KIND single_forward
  SPEC "${BUDDY_MMS_SPEC}"
  NUM_THREADS "${_threads}"
  RUNNER_SRC MMSRunner.cpp
  RUNNER_HDR include/buddy/runtime/models/MMSRunner.h
  RUNNER_PLUGIN_SRC MMSRunnerPlugin.cpp
  MODEL_PLUGIN_SRC MMSServerModelPlugin.cpp
  LOCAL_MODEL "${BUDDY_MMS_MODEL_PATH}"
  LOCAL_MODEL_ENV MMS_MODEL_PATH
  IMPORT_SCRIPT "${_codegen}/import_mms.py"
  IMPORT_DEPS "${_codegen}/gen_mms_manifest.py" ${_inputs}
  IMPORT_PAYLOADS text.data vocab.json
  ASSET_FILES "${CMAKE_CURRENT_BINARY_DIR}/vocab.json"
  SINGLE_FORWARD_STAGES ${_stages}
  LOWER_SCRIPT "${_codegen}/lower_to_obj.sh"
  MANIFEST_SCRIPT "${_codegen}/gen_mms_manifest.py"
  MODEL_SO_NAME mms_model.so
)
foreach(_stage IN LISTS _stages)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${_stage}_subgraph.o"
    APPEND DEPENDS "${_codegen}/schedule.mlir")
endforeach()

if(BUDDY_ENABLE_TESTS AND NOT IS_RVV_CROSSCOMPILE)
  set(_tests "${CMAKE_SOURCE_DIR}/tests/Models/MMS")
  add_executable(mms-synthesis-test "${_tests}/validate_synthesis.cpp")
  target_link_libraries(mms-synthesis-test PRIVATE buddy_models_mms buddy_runtime_rax_dependencies)
  add_executable(mms-server-abi-test "${_tests}/validate_server_abi.cpp")
  target_link_libraries(mms-server-abi-test PRIVATE buddy-server-core)
endif()
