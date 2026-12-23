# PaddleOCR-VL OCR vision-language model integration.
#
# Uses the shared buddy-codegen model entry point with MODEL_KIND=single_forward.
# PaddleOCR-VL keeps a custom import and manifest generator (like ColBERTv2)
# because the generic DeepSeek path is LLM prefill/decode + KV-cache specific.

include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_PADDLEOCR_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
  CACHE FILEPATH "PaddleOCR-VL variant spec JSON, e.g. specs/f32.json")
set(BUDDY_PADDLEOCR_MODEL_PATH "" CACHE PATH
  "Local HuggingFace lvyufeng/PaddleOCR-VL-0.9B snapshot dir")
option(BUDDY_PADDLEOCR_K3_IME
  "Use SpacemiT K3 A100 FP16 IME lowering for PaddleOCR-VL"
  OFF)

file(READ "${BUDDY_PADDLEOCR_SPEC}" _paddleocr_spec_json)
string(JSON _paddleocr_f32_aux_size ERROR_VARIABLE _paddleocr_json_error
  GET "${_paddleocr_spec_json}" params_f32_size)
if(NOT _paddleocr_json_error AND _paddleocr_f32_aux_size GREATER 0)
  set(_paddleocr_payloads arg1.data)
endif()

set(_paddleocr_ime OFF)
if(BUDDY_PADDLEOCR_K3_IME)
  set(_paddleocr_ime ON)
else()
  string(JSON _paddleocr_spec_ime ERROR_VARIABLE _paddleocr_ime_err
    GET "${_paddleocr_spec_json}" ime)
  if(NOT _paddleocr_ime_err AND _paddleocr_spec_ime STREQUAL "ON")
    set(_paddleocr_ime ON)
  elseif(NOT _paddleocr_ime_err AND _paddleocr_spec_ime STREQUAL "true")
    set(_paddleocr_ime ON)
  endif()
endif()

string(JSON _paddleocr_kv ERROR_VARIABLE _kv_err GET "${_paddleocr_spec_json}" kv_cache)
if(NOT _kv_err AND _paddleocr_kv)
  foreach(_field precision last_token_only max_seq_len max_cache_len sample_image)
    string(JSON _${_field} GET "${_paddleocr_spec_json}" "${_field}")
  endforeach()
  if(NOT _precision STREQUAL "f16" OR NOT _last_token_only OR NOT _sample_image
     OR NOT _paddleocr_f32_aux_size GREATER 0 OR NOT _max_cache_len GREATER _max_seq_len)
    message(FATAL_ERROR "PaddleOCR KV requires FP16, auxiliary weights, fixed image inputs, last-token logits and space in the KV cache")
  endif()
  set(_paddleocr_stages prefill decode)
  set(_paddleocr_abi kv_abi.json)
endif()

# Both variants import the local checkpoint and its Python implementation.
# Changes to the processor or tokenizer also invalidate the fixed prompt.
if(BUDDY_PADDLEOCR_MODEL_PATH)
  file(GLOB _paddleocr_inputs CONFIGURE_DEPENDS
    "${BUDDY_PADDLEOCR_MODEL_PATH}/*.safetensors"
    "${BUDDY_PADDLEOCR_MODEL_PATH}/pytorch_model*.bin"
    "${BUDDY_PADDLEOCR_MODEL_PATH}/*.py"
    "${BUDDY_PADDLEOCR_MODEL_PATH}/*.json"
    "${BUDDY_PADDLEOCR_MODEL_PATH}/*.jinja"
    "${BUDDY_PADDLEOCR_MODEL_PATH}/tokenizer.model")
endif()
string(JSON _paddleocr_sample ERROR_VARIABLE _sample_err GET "${_paddleocr_spec_json}" sample_image)
if(NOT _sample_err AND _paddleocr_sample)
  get_filename_component(_image "${_paddleocr_sample}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
  list(APPEND _paddleocr_inputs "${_image}")
  list(APPEND _paddleocr_payloads input_ids.i64 attention_mask.i64 position_ids.i64)
endif()

if(_paddleocr_ime)
  if(NOT _paddleocr_kv)
    message(FATAL_ERROR
      "PaddleOCR K3 IME requires kv_cache=true for prefill and decode stages")
  endif()
  if(NOT IS_RVV_CROSSCOMPILE AND NOT HAVE_LOCAL_RVV)
    message(FATAL_ERROR
      "BUDDY_PADDLEOCR_K3_IME requires RISC-V cross-compilation or local RVV")
  endif()
  if(NOT BUDDY_RISCV_VLEN STREQUAL "1024")
    message(FATAL_ERROR
      "BUDDY_PADDLEOCR_K3_IME requires BUDDY_RISCV_VLEN=1024; got '${BUDDY_RISCV_VLEN}'")
  endif()
  string(JSON _paddleocr_precision ERROR_VARIABLE _paddleocr_prec_err
    GET "${_paddleocr_spec_json}" precision)
  if(_paddleocr_prec_err OR NOT _paddleocr_precision STREQUAL "f16")
    message(FATAL_ERROR
      "BUDDY_PADDLEOCR_K3_IME requires a spec with precision=f16")
  endif()
  if(NOT BUDDY_RISCV_ENABLE_ZFH_ZVFH)
    message(FATAL_ERROR "PaddleOCR K3 requires BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON")
  endif()
endif()

string(JSON _paddleocr_num_threads ERROR_VARIABLE _paddleocr_threads_err
  GET "${_paddleocr_spec_json}" num_threads)
if(_paddleocr_threads_err OR NOT _paddleocr_num_threads)
  set(_paddleocr_num_threads 1)
endif()

buddy_add_model(
  NAME paddleocr
  MODEL_KIND single_forward
  SPEC "${BUDDY_PADDLEOCR_SPEC}"
  NUM_THREADS "${_paddleocr_num_threads}"
  RUNNER_SRC PaddleOCRRunner.cpp
  EXTRA_SRCS PaddleOCRRuntime.cpp
  RUNNER_PLUGIN_SRC PaddleOCRRunnerPlugin.cpp
  RUNNER_HDR include/buddy/runtime/models/PaddleOCRRunner.h
  LOCAL_MODEL "${BUDDY_PADDLEOCR_MODEL_PATH}"
  LOCAL_MODEL_ENV PADDLEOCR_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_paddleocr.py"
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_paddleocr_manifest.py"
  MODEL_SO_NAME paddleocr_model.so
  SINGLE_FORWARD_STAGES ${_paddleocr_stages}
  LOWER_ENV "BUDDY_PADDLEOCR_IME=${_paddleocr_ime}"
  IMPORT_ABI "${_paddleocr_abi}"
  IMPORT_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_paddleocr_manifest.py" ${_paddleocr_inputs}
  IMPORT_PAYLOADS ${_paddleocr_payloads}
  ASSET_FILES
    "${BUDDY_PADDLEOCR_MODEL_PATH}/tokenizer.json"
)
