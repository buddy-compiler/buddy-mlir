# Kimi-Audio-7B-Instruct (moonshotai/Kimi-Audio-7B-Instruct) model integration.
#
# Uses the shared buddy-codegen model entry point with MODEL_KIND=single_forward
# (plus optional kv_cache decode graph enabled via spec "kv_cache": true).

include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_KIMI_AUDIO_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/w8a16.json"
  CACHE FILEPATH "Kimi-Audio variant spec JSON, e.g. specs/f16.json or specs/w8a16_k3.json")
set(BUDDY_KIMI_AUDIO_MODEL_PATH "" CACHE PATH
  "Local HuggingFace/ModelScope moonshotai/Kimi-Audio-7B-Instruct snapshot dir")
option(BUDDY_KIMI_AUDIO_K3_IME
  "Use SpacemiT K3 A100 FP16 IME lowering for Kimi-Audio"
  OFF)

file(READ "${BUDDY_KIMI_AUDIO_SPEC}" _kimi_spec_json)

set(_kimi_extra_weights)
string(JSON _kimi_i8_size ERROR_VARIABLE _kimi_i8_err
  GET "${_kimi_spec_json}" params_i8_size)
if(NOT _kimi_i8_err AND _kimi_i8_size GREATER 0)
  set(_kimi_extra_weights arg1.data)
endif()

set(_kimi_ime OFF)
if(BUDDY_KIMI_AUDIO_K3_IME)
  set(_kimi_ime ON)
else()
  string(JSON _kimi_spec_ime ERROR_VARIABLE _kimi_ime_err
    GET "${_kimi_spec_json}" ime)
  if(NOT _kimi_ime_err AND (_kimi_spec_ime STREQUAL "ON" OR _kimi_spec_ime STREQUAL "true"))
    set(_kimi_ime ON)
  endif()
endif()

set(_kimi_ime_marker "${CMAKE_CURRENT_BINARY_DIR}/.kimi_audio_ime_enabled")
if(_kimi_ime)
  if(NOT IS_RVV_CROSSCOMPILE AND NOT HAVE_LOCAL_RVV)
    message(FATAL_ERROR
      "BUDDY_KIMI_AUDIO_K3_IME requires RISC-V cross-compilation or local RVV")
  endif()
  if(NOT BUDDY_RISCV_VLEN STREQUAL "1024")
    message(FATAL_ERROR
      "BUDDY_KIMI_AUDIO_K3_IME requires BUDDY_RISCV_VLEN=1024; got '${BUDDY_RISCV_VLEN}'")
  endif()
  string(JSON _kimi_precision ERROR_VARIABLE _kimi_prec_err
    GET "${_kimi_spec_json}" precision)
  if(_kimi_prec_err OR (NOT _kimi_precision STREQUAL "f16" AND NOT _kimi_precision STREQUAL "w8a16"))
    message(FATAL_ERROR
      "BUDDY_KIMI_AUDIO_K3_IME requires a spec with precision=f16 or precision=w8a16")
  endif()
  file(WRITE "${_kimi_ime_marker}" "ON\n")
else()
  file(REMOVE "${_kimi_ime_marker}")
endif()

string(JSON _kimi_num_threads ERROR_VARIABLE _kimi_threads_err
  GET "${_kimi_spec_json}" num_threads)
if(_kimi_threads_err OR NOT _kimi_num_threads)
  set(_kimi_num_threads 8)
endif()

# Resolve model options into the spec shared by import and manifest generation.
option(BUDDY_KIMI_AUDIO_X86_DECODE_GQA "Fuse native x86 W8A16 decode GQA" OFF)
option(BUDDY_KIMI_AUDIO_DECODE_GQA
  "Fuse W8A16 decode GQA on native x86 or K3 A100" OFF)
option(BUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS "Share packed INT8 weights on native x86" OFF)
option(BUDDY_KIMI_AUDIO_PACKED_WEIGHTS
  "Share packed INT8 weights on native x86 or K3 A100" OFF)
string(JSON _kimi_kv_cache ERROR_VARIABLE _kimi_kv_err GET "${_kimi_spec_json}" kv_cache)
if((BUDDY_KIMI_AUDIO_X86_DECODE_GQA OR BUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS) AND
   (CMAKE_CROSSCOMPILING OR NOT _kimi_extra_weights OR _kimi_ime OR
    _kimi_kv_err OR NOT _kimi_kv_cache OR
    NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"))
  message(FATAL_ERROR "Kimi x86 optimizations require native W8A16 with KV decode")
endif()
set(_kimi_packed OFF)
if(BUDDY_KIMI_AUDIO_PACKED_WEIGHTS OR BUDDY_KIMI_AUDIO_X86_PACKED_WEIGHTS)
  if(NOT _kimi_extra_weights OR _kimi_kv_err OR NOT _kimi_kv_cache)
    message(FATAL_ERROR "Kimi packed weights require W8A16 with KV decode")
  endif()
  if(NOT _kimi_ime AND
     (CMAKE_CROSSCOMPILING OR IS_RVV_CROSSCOMPILE OR
      NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"))
    message(FATAL_ERROR "Kimi packed weights support native x86 or K3 A100 IME")
  endif()
  set(_kimi_packed ON)
endif()
set(_kimi_panel 0)
set(_kimi_gqa false)
if(_kimi_packed)
  set(_kimi_panel 64)
  string(JSON _kimi_spec_json SET "${_kimi_spec_json}" weight_i8_file "\"packed/arg1.data\"")
  list(APPEND _kimi_extra_weights packed/arg1.data)
endif()
if(BUDDY_KIMI_AUDIO_DECODE_GQA OR BUDDY_KIMI_AUDIO_X86_DECODE_GQA)
  if(NOT _kimi_extra_weights OR _kimi_kv_err OR NOT _kimi_kv_cache)
    message(FATAL_ERROR "Kimi decode GQA requires W8A16 with KV decode")
  endif()
  if(NOT _kimi_ime AND
     (CMAKE_CROSSCOMPILING OR IS_RVV_CROSSCOMPILE OR
      NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"))
    message(FATAL_ERROR "Kimi decode GQA supports native x86 or K3 A100 IME")
  endif()
  set(_kimi_gqa true)
endif()
string(JSON _kimi_spec_json SET "${_kimi_spec_json}" weight_pack_panel ${_kimi_panel})
string(JSON _kimi_spec_json SET "${_kimi_spec_json}" decode_gqa ${_kimi_gqa})
set(_kimi_import_spec "${CMAKE_CURRENT_BINARY_DIR}/kimi_audio_import_spec.json")
file(CONFIGURE OUTPUT "${_kimi_import_spec}" CONTENT "@_kimi_spec_json@\n" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${BUDDY_KIMI_AUDIO_SPEC}")
set(_kimi_import_args)
if(BUDDY_MODEL_REUSE_WEIGHTS)
  list(APPEND _kimi_import_args --reuse-existing-weights)
endif()

buddy_add_model(
  NAME kimi_audio
  MODEL_KIND single_forward
  SPEC "${_kimi_import_spec}"
  IMPORT_ARGS ${_kimi_import_args}
  NUM_THREADS "${_kimi_num_threads}"
  RUNNER_SRC KimiAudioRunner.cpp
  RUNNER_PLUGIN_SRC KimiAudioRunnerPlugin.cpp
  RUNNER_HDR include/buddy/runtime/models/KimiAudioRunner.h
  LOCAL_MODEL "${BUDDY_KIMI_AUDIO_MODEL_PATH}"
  LOCAL_MODEL_ENV KIMI_AUDIO_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_kimi_audio.py"
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_kimi_audio_manifest.py"
  MODEL_SO_NAME kimi_audio_model.so
  EXTRA_WEIGHT_FILES ${_kimi_extra_weights}
  ASSET_FILES
    "${BUDDY_KIMI_AUDIO_MODEL_PATH}/tiktoken.model"
)
