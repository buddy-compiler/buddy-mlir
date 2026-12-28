# LTX-Video (2B, 0.9.6 distilled) text and image to video model integration.
#
# The text encoder, the transformer and the VAE are compiled as seven stages
# (codegen/import_ltx_video.py); the runner owns the sampling loop and the
# MP4 encoding. See README.md for the inputs below.

include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_LTX_VIDEO_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/bf16_512x288.json"
  CACHE FILEPATH "LTX-Video variant spec JSON")
set(BUDDY_LTX_VIDEO_CHECKPOINT ""
  CACHE FILEPATH "ltxv-2b-0.9.6-distilled-04-25.safetensors")
set(BUDDY_LTX_VIDEO_TEXT_ENCODER ""
  CACHE PATH "Directory with text_encoder/ and tokenizer/ of T5 v1.1 XXL")
set(BUDDY_LTX_VIDEO_FFMPEG ""
  CACHE FILEPATH "Static riscv64 ffmpeg with libx264, packaged as the encoder")

foreach(_input CHECKPOINT TEXT_ENCODER FFMPEG)
  if(NOT EXISTS "${BUDDY_LTX_VIDEO_${_input}}")
    message(FATAL_ERROR
      "LTX-Video needs BUDDY_LTX_VIDEO_${_input} (models/ltx_video/README.md)")
  endif()
endforeach()
# It is packaged under its own name, and the manifest names it "ffmpeg".
get_filename_component(_ltx_ffmpeg_name "${BUDDY_LTX_VIDEO_FFMPEG}" NAME)
if(NOT _ltx_ffmpeg_name STREQUAL "ffmpeg")
  message(FATAL_ERROR
    "BUDDY_LTX_VIDEO_FFMPEG: the file must be named ffmpeg, not "
    "${_ltx_ffmpeg_name}")
endif()
if(NOT IS_RVV_CROSSCOMPILE AND NOT HAVE_LOCAL_RVV)
  message(FATAL_ERROR
    "LTX-Video is compiled to RVV kernels: RISC-V cross-compilation or a "
    "RISC-V host with RVV is required")
endif()

file(READ "${BUDDY_LTX_VIDEO_SPEC}" _ltx_spec)
string(JSON _ltx_threads GET "${_ltx_spec}" num_threads)

# The files the importer reads: replacing one imports the model again.
set(_ltx_inputs
  "${BUDDY_LTX_VIDEO_CHECKPOINT}"
  "${BUDDY_LTX_VIDEO_TEXT_ENCODER}/text_encoder/model.safetensors.index.json")
string(JSON _ltx_files GET "${_ltx_spec}" text_encoder_sha256)
string(JSON _ltx_count LENGTH "${_ltx_files}")
math(EXPR _ltx_last "${_ltx_count} - 1")
foreach(_i RANGE ${_ltx_last})
  string(JSON _file MEMBER "${_ltx_files}" ${_i})
  list(APPEND _ltx_inputs "${BUDDY_LTX_VIDEO_TEXT_ENCODER}/${_file}")
endforeach()

buddy_add_model(
  NAME ltx_video
  MODEL_KIND single_forward
  SPEC "${BUDDY_LTX_VIDEO_SPEC}"
  NUM_THREADS "${_ltx_threads}"
  RUNNER_SRC LtxVideoRunner.cpp
  RUNNER_PLUGIN_SRC LtxVideoRunnerPlugin.cpp
  LOCAL_MODEL "${BUDDY_LTX_VIDEO_CHECKPOINT}"
  LOCAL_MODEL_ENV LTX_VIDEO_CHECKPOINT
  IMPORT_ENV "LTX_VIDEO_TEXT_ENCODER=${BUDDY_LTX_VIDEO_TEXT_ENCODER}"
  IMPORT_PAYLOADS text_encoder.data tokenizer.json
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_ltx_video.py"
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_ltx_video_manifest.py"
  MODEL_SO_NAME ltx_video_model.so
  SINGLE_FORWARD_STAGES
    dit_prepare dit_block dit_final vae_decoder vae_encoder t5_block t5_final
  IMPORT_ABI ltx_abi.json
  IMPORT_DEPS
    ${_ltx_inputs}
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/ltx_model.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/ltx_kernels.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/ltx_ime.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_kernels.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/release_buffers.py"
  ASSET_FILES
    "${BUDDY_LTX_VIDEO_FFMPEG}"
)

# BgeM3Tokenizer.h, a SentencePiece unigram tokenizer as T5 has.
target_include_directories(buddy_models_ltx_video PRIVATE
  "${CMAKE_SOURCE_DIR}/models/bge_m3/include")
