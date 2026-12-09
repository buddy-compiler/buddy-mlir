# ══════════════════════════════════════════════════════════════════════════════
# Qwen4-MoE (Qwen4-35B-A3B), text decoder — buddy-codegen
#
# The text decoder of the vision-language model, traced as one step with
# explicit states (tools/buddy-codegen/qwen4_moe.py, Qwen4Step): Gated
# DeltaNet linear attention, full attention over a KV cache, MoE blocks,
# hyper-connection residuals and the hashed n-gram embedding (PLE). With
# variant w4g32 its Linear layers, experts, attention and gated delta rule
# become the int4 / f32 kernels of graph/transform/k3_w4.py. The session
# (codegen/gen_session.py) is generated after the import, from the
# arguments and results of the compiled functions (qwen4_abi.json) and the
# n-gram hash (qwen4_ngram.json); it looks the n-gram embedding up in the
# int8 table the import writes (ngram-q8.data), packed into the .rax.
# docs/K3Qwen4MoE.md.
# ══════════════════════════════════════════════════════════════════════════════

include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)
include(ProcessorCount)

ProcessorCount(_BUDDY_QWEN4_MOE_DEFAULT_COMPILE_JOBS)
if(_BUDDY_QWEN4_MOE_DEFAULT_COMPILE_JOBS EQUAL 0)
  set(_BUDDY_QWEN4_MOE_DEFAULT_COMPILE_JOBS 1)
endif()

set(BUDDY_QWEN4_MOE_SPEC
  "${CMAKE_CURRENT_SOURCE_DIR}/specs/k3_w4g32.json"
  CACHE FILEPATH "Qwen4-MoE variant spec JSON")
set(BUDDY_QWEN4_MOE_HF_CONFIG ""
  CACHE FILEPATH "Optional: HuggingFace config.json of the Qwen4-MoE model")
set(BUDDY_QWEN4_MOE_LOCAL_MODEL ""
  CACHE PATH "Optional: local HF Qwen4-MoE snapshot directory")
set(BUDDY_QWEN4_MOE_COMPILE_JOBS
  "${_BUDDY_QWEN4_MOE_DEFAULT_COMPILE_JOBS}"
  CACHE STRING "Parallel MLIR→.o jobs when using compile_pipeline.py")

set(_QWEN4_BIN "${CMAKE_CURRENT_BINARY_DIR}")

buddy_add_model(
  NAME qwen4_moe
  SPEC "${BUDDY_QWEN4_MOE_SPEC}"
  RUNNER_SRC Qwen4MoeRunner.cpp
  RUNNER_PLUGIN_SRC Qwen4MoeRunnerPlugin.cpp
  HF_CONFIG "${BUDDY_QWEN4_MOE_HF_CONFIG}"
  LOCAL_MODEL "${BUDDY_QWEN4_MOE_LOCAL_MODEL}"
  LOCAL_MODEL_ENV QWEN4_MOE_MODEL_PATH
  COMPILE_JOBS "${BUDDY_QWEN4_MOE_COMPILE_JOBS}"
  SESSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_session.py"
  SESSION_ARGS
    --abi "${_QWEN4_BIN}/qwen4_abi.json"
    --ngram "${_QWEN4_BIN}/qwen4_ngram.json"
  IMPORT_DEPENDS
    "${CMAKE_SOURCE_DIR}/tools/buddy-codegen/qwen4_moe.py"
  IMPORT_BYPRODUCTS
    "${_QWEN4_BIN}/qwen4_abi.json"
    "${_QWEN4_BIN}/qwen4_ngram.json"
    "${_QWEN4_BIN}/ngram-q8.data"
    "${_QWEN4_BIN}/vocab.txt"
  ASSET_FILES "${_QWEN4_BIN}/vocab.txt"
)
