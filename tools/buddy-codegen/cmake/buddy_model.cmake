# ===- buddy_model.cmake - Config-driven model build ------------------------===
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===------------------------------------------------------------------------===
#
# Thin CMake layer that delegates heavy lifting to the buddy-codegen Python
# scripts.  A model's CMakeLists.txt simply calls:
#
#   include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)
#
#   buddy_add_model(
#     NAME        deepseek_r1
#     SPEC        ${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json
#     RUNNER_SRC  DeepSeekR1Runner.cpp
#     RUNNER_HDR  include/buddy/runtime/models/DeepSeekR1Runner.h
#   )
#
# This creates:
#   - Target:  buddy_models_<NAME>        (static library)
#   - Target:  <NAME>_model_so            (shared library with MLIR .o)
#   - Target:  <NAME>_rax                 (.rax manifest + vocab.txt)
#
# ===----------------------------------------------------------------------===

set(BUDDY_CODEGEN_DIR "${CMAKE_SOURCE_DIR}/tools/buddy-codegen"
    CACHE PATH "Path to buddy-codegen scripts")
include("${CMAKE_CURRENT_LIST_DIR}/buddy_rvv_vlen.cmake")

option(BUDDY_RAX_EMBED_PAYLOAD
  "Embed model .so / weights / vocab into .rax payload segment"
  ON)

option(IS_RVV_CROSSCOMPILE
  "Enable RVV cross-compilation for the model and runner package (riscv64 target)"
  OFF)
option(BUDDY_MODEL_LAYER_PARTITION
  "Build supported models with template-based layer partitioning"
  OFF)
option(BUDDY_MODEL_LEGACY_LAYER_PARTITION
  "Use legacy per-region layer partitioning instead of template-based layer partitioning"
  OFF)
option(BUDDY_MODEL_LAYER_PARTITION_DEBUG_WRAPPERS
  "Emit per-partition forward_* debug wrapper MLIR files for legacy layer partitioning"
  OFF)
option(BUDDY_MODEL_REUSE_WEIGHTS
  "Reuse existing model weight data when a matching weight manifest is present"
  ON)
set(RISCV_GNU_TOOLCHAIN "" CACHE PATH
  "Path to RISCV GNU toolchain root (expects <root>/sysroot)")
set(RISCV_OMP_SHARED "" CACHE FILEPATH
  "Path to target OpenMP shared library for RVV link (e.g. libomp.so)")
set(RISCV_MLIR_C_RUNNER_UTILS "" CACHE FILEPATH
  "Path to target mlir_c_runner_utils shared library for RVV link")
set(BUDDY_RISCV_VLEN "" CACHE STRING
  "RISC-V targets: the exact VLEN in bits (e.g. 1024 for the SpacemiT K3 A100 cores), the one setting of the VLEN of a build (llc options, VIR lowering, the check when the model library loads); empty: any")
set(RISCV_LLVM_BUILD_DIR "" CACHE PATH
  "riscv64 LLVM/MLIR build dir for the RVV plugins (lib/libLLVMSupport.a, include/llvm/Config)")
if(NOT DEFINED BUDDY_MLIR_BUILD_DIR)
  if(DEFINED BUDDY_BUILD_DIR)
    set(_BUDDY_MLIR_BUILD_DIR_DEFAULT "${BUDDY_BUILD_DIR}")
  else()
    set(_BUDDY_MLIR_BUILD_DIR_DEFAULT "${CMAKE_BINARY_DIR}")
  endif()
  set(BUDDY_MLIR_BUILD_DIR "${_BUDDY_MLIR_BUILD_DIR_DEFAULT}" CACHE PATH
    "buddy-mlir build dir used to derive ../llvm/build/bin/clang(++)")
endif()

# ──────────────────────────────────────────────────────────────────────────────
# _buddy_rvv_cross_plugins(<plugin target>...)
#
# IS_RVV_CROSSCOMPILE: the .rax must carry riscv64 plugins, but the plugin
# targets are built by the host compiler (buddy-cli and the tests link their
# static library ${LIB_TARGET}). This moves each host plugin to ${BIN}/host and
# builds a riscv64 one in its place, ${BIN}/<OUTPUT_NAME>.so, with the cross
# clang++: the plugin source, the sources of ${LIB_TARGET} and of
# buddy_runtime_llm, compiled with the include directories of the host target
# and linked with LLVMSupport from RISCV_LLVM_BUILD_DIR.
# Reads the caller's variables; sets _BUDDY_RVV_PLUGIN_FILES in the caller.
# ──────────────────────────────────────────────────────────────────────────────
function(_buddy_rvv_cross_plugins)
  set(_cxx "${BUDDY_MLIR_BUILD_DIR}/../llvm/build/bin/clang++")
  set(_dir "${BIN}/rv64")
  set(_march "rv64gcv")
  if(BUDDY_RISCV_ENABLE_ZFH_ZVFH)
    string(APPEND _march "_zfh_zvfh")
  endif()
  set(_target_opts
    --target=riscv64-unknown-linux-gnu
    "--sysroot=${RISCV_GNU_TOOLCHAIN}/sysroot"
    "--gcc-toolchain=${RISCV_GNU_TOOLCHAIN}")

  # Header-only FlatBuffers: when it lives in /usr/include it is reached
  # through a directory of its own, as /usr/include holds host headers.
  set(_fb_dir "${_dir}/flatbuffers-include")
  file(MAKE_DIRECTORY "${_fb_dir}")
  file(CREATE_LINK "${FLATBUFFERS_INCLUDE_DIR}/flatbuffers"
       "${_fb_dir}/flatbuffers" SYMBOLIC)

  # The cross LLVM build's llvm/Config comes before the host build's.
  set(_incs
    "-I${RISCV_LLVM_BUILD_DIR}/include"
    "-I${_fb_dir}"
    "-I$<JOIN:$<FILTER:$<TARGET_PROPERTY:${LIB_TARGET},INCLUDE_DIRECTORIES>,EXCLUDE,^/usr(/local)?/include/?$>,$<SEMICOLON>-I>")
  # The plugins go into packages: no paths of the build machine in the
  # assertion messages of the headers.
  set(_cxxflags -std=c++17 -O2 -DNDEBUG -fPIC "-march=${_march}"
    "-ffile-prefix-map=${BUDDY_SOURCE_DIR}=/build/buddy-mlir"
    "-ffile-prefix-map=${LLVM_BUILD_MAIN_SRC_DIR}=/build/llvm"
    "-ffile-prefix-map=${RISCV_GNU_TOOLCHAIN}=/build/toolchain")

  set(_srcs)
  foreach(_src ${MDL_RUNTIME_SOURCES})
    get_filename_component(_src "${_src}" ABSOLUTE
                           BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    list(APPEND _srcs "${_src}")
  endforeach()
  if(NOT MDL_MODEL_KIND STREQUAL "single_forward")
    get_target_property(_llm_dir buddy_runtime_llm SOURCE_DIR)
    get_target_property(_llm_srcs buddy_runtime_llm SOURCES)
    foreach(_src ${_llm_srcs})
      list(APPEND _srcs "${_llm_dir}/${_src}")
    endforeach()
  endif()
  # ModelSession.h is generated with ModelSession.cpp.
  set(_gen_deps buddy-rax-gen)
  if(NOT MDL_MODEL_KIND STREQUAL "single_forward")
    list(APPEND _gen_deps "${GEN_SESS_CC}")
  endif()

  set(_objs)
  foreach(_src ${_srcs})
    get_filename_component(_name "${_src}" NAME_WE)
    set(_obj "${_dir}/${_name}.o")
    add_custom_command(
      OUTPUT "${_obj}"
      COMMAND "${_cxx}" ${_target_opts} ${_cxxflags} ${_incs}
              -MD -MF "${_obj}.d" -c "${_src}" -o "${_obj}"
      DEPENDS "${_src}" ${_gen_deps}
      DEPFILE "${_obj}.d"
      COMMENT "[${MDL_NAME}] riscv64: compiling ${_name}"
      COMMAND_EXPAND_LISTS
      VERBATIM)
    list(APPEND _objs "${_obj}")
  endforeach()

  set(_files)
  set(_cross_link_libs)
  foreach(_lib ${MDL_RISCV_RUNTIME_LINK_LIBS})
    list(APPEND _cross_link_libs "$<TARGET_FILE:${_lib}>")
  endforeach()
  foreach(_plugin ${ARGN})
    get_target_property(_out ${_plugin} OUTPUT_NAME)
    get_target_property(_plugin_srcs ${_plugin} SOURCES)
    set_target_properties(${_plugin} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${BIN}/host"
      RUNTIME_OUTPUT_DIRECTORY "${BIN}/host")
    set(_obj "${_dir}/${_out}.o")
    set(_so "${BIN}/${_out}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    add_custom_command(
      OUTPUT "${_obj}"
      COMMAND "${_cxx}" ${_target_opts} ${_cxxflags} ${_incs}
              -MD -MF "${_obj}.d" -c "${_plugin_srcs}" -o "${_obj}"
      DEPENDS "${_plugin_srcs}" ${_gen_deps}
      DEPFILE "${_obj}.d"
      COMMENT "[${MDL_NAME}] riscv64: compiling ${_out}"
      COMMAND_EXPAND_LISTS
      VERBATIM)
    add_custom_command(
      OUTPUT "${_so}"
      COMMAND "${_cxx}" ${_target_opts} -shared -fPIC -o "${_so}"
              "${_obj}" ${_objs}
              ${_cross_link_libs}
              "${RISCV_LLVM_BUILD_DIR}/lib/libLLVMSupport.a"
              "${RISCV_LLVM_BUILD_DIR}/lib/libLLVMDemangle.a"
              -ldl -lpthread
      DEPENDS "${_obj}" ${_objs} ${MDL_RISCV_RUNTIME_LINK_LIBS}
      COMMENT "[${MDL_NAME}] riscv64: linking ${_out}${CMAKE_SHARED_LIBRARY_SUFFIX}"
      VERBATIM)
    list(APPEND _files "${_so}")
  endforeach()
  set(_BUDDY_RVV_PLUGIN_FILES "${_files}" PARENT_SCOPE)
endfunction()

# ──────────────────────────────────────────────────────────────────────────────
# buddy_add_model(
#   NAME          <model_family>            e.g. deepseek_r1
#   SPEC          <variant_spec.json>       full path to variant spec
#   RUNNER_SRC    <file.cpp>                model-specific runner source
#   [RUNNER_PLUGIN_SRC <file.cpp>]          C ABI plugin wrapper source
#   [RUNNER_HDR   <file.h>]                 model-specific runner header
#   [MODEL_PLUGIN_SRC <file.cpp>]           server model plugin wrapper source
#   [MODEL_PLUGIN_LIBRARY <URI_OR_NAME>]    optional server plugin URI
#   [EXTRA_SRCS <file.cpp>...]              optional model runtime sources
#   [HF_CONFIG    <config.json>]            optional HuggingFace config path
#   [LOCAL_MODEL  <dir>]                    optional: HF snapshot dir for import
#                                           (sets DEEPSEEKR1_MODEL_PATH)
#   [BUILD_DIR    <dir>]                    mode A: use pre-built .o files
#   [MLIR_DIR     <dir>]                    mode B: use pre-generated MLIR files
#   [NUM_THREADS  <N>]                      OpenMP threads (default from spec)
#   [LLC_ATTRS    <string>]                 LLC target attributes
#   [COMPILE_JOBS <N>]                      parallel MLIR compilation jobs
#   [MODEL_KIND   <kind>]                   llm_prefill_decode (default),
#                                           single_forward, or
#                                           qwen3_vl_multimodal
#   [IMPORT_SCRIPT <path>]                  custom importer for single_forward
#   [LOWER_SCRIPT <path>]                   single_forward: lowers subgraph0.mlir
#                                           to subgraph0.o (lower_to_obj.sh
#                                           arguments, PYTHON in the
#                                           environment) instead of the
#                                           default pipeline
#   [MANIFEST_SCRIPT <path>]                custom RHAL manifest generator
#   [IMPORT_ENV <NAME=value>...]            more environment of a single-forward importer
#   [LOCAL_MODEL_ENV <name>]                env var used for LOCAL_MODEL in importer
#   [MODEL_SO_NAME <name>]                  output model shared library basename
#   [TIERED_KV_CACHE ON|OFF]                build multiple cache-sized entrypoints
#   [TIERED_CACHE_SIZES <list>]             e.g. "32;64;128;256;512;1024"
#   [ASSET_FILES <list>]                    files copied next to the .rax
#   [RUNTIME_LINK_LIBS <list>]              extra libraries for runner static lib
#   [RISCV_RUNTIME_LINK_LIBS <list>]        cross-plugin-only static library targets
#   [TEMPLATE_PARTITION_CAPABLE ON|OFF]     supports template partitioning
#   [SINGLE_FORWARD_STAGES <list>]          named forward/subgraph pairs
#   [IMPORT_PAYLOADS <list>]                extra files the import writes into the model directory, for packaging
#   [IMPORT_ABI <filename>]                 metadata emitted for the manifest
#   [IMPORT_DEPS <list>]                    extra import inputs
#   [LOWER_ENV <list>]                      model-specific lowering environment
# )
# ──────────────────────────────────────────────────────────────────────────────

function(_buddy_compile_generated_subgraphs)
  cmake_parse_arguments(
    GEN
    ""
    "OUTPUT;MLIR_DIR;PATTERN;LOWER_SCRIPT;IMPORT_DEP;NUM_THREADS"
    "LLC_ATTRS;EXTRA_DEPS"
    ${ARGN}
  )

  if(NOT GEN_OUTPUT
     OR NOT GEN_MLIR_DIR
     OR NOT GEN_PATTERN
     OR NOT GEN_LOWER_SCRIPT
     OR NOT GEN_IMPORT_DEP)
    message(FATAL_ERROR
      "_buddy_compile_generated_subgraphs: missing required argument")
  endif()

  if(NOT GEN_NUM_THREADS)
    set(GEN_NUM_THREADS 1)
  endif()

  set(_GEN_COMPILE_SCRIPT
    "set -euo pipefail; mlir_dir=\"\$1\"; pattern=\"\$2\"; lower_script=\"\$3\"; buddy_opt=\"\$4\"; llvm_tools_dir=\"\$5\"; output=\"\$6\"; num_threads=\"\$7\"; linker=\"\$8\"; shift 8; mapfile -t inputs < <(find \"\$mlir_dir\" -maxdepth 1 -type f -name \"\$pattern\" -print | sort -V); if [[ \${#inputs[@]} -eq 0 ]]; then echo \"ERROR: no generated subgraph MLIR matched: \$mlir_dir/\$pattern\" >&2; exit 1; fi; objects=(); for input in \"\${inputs[@]}\"; do object=\"\${input%.mlir}.o\"; echo \"[compile-generated-subgraph] \$input -> \$object\"; bash \"\$lower_script\" \"\$buddy_opt\" \"\$llvm_tools_dir\" \"\$input\" \"\$object\" \"\$num_threads\" \"\$@\"; objects+=(\"\$object\"); done; \"\$linker\" -r -o \"\$output\" \"\${objects[@]}\""
  )

  add_custom_command(
    OUTPUT "${GEN_OUTPUT}"
    COMMAND bash -c
      "${_GEN_COMPILE_SCRIPT}"
      _
      "${GEN_MLIR_DIR}"
      "${GEN_PATTERN}"
      "${GEN_LOWER_SCRIPT}"
      "${BUDDY_BINARY_DIR}/buddy-opt"
      "${LLVM_TOOLS_BINARY_DIR}"
      "${GEN_OUTPUT}"
      "${GEN_NUM_THREADS}"
      "${CMAKE_LINKER}"
      ${GEN_LLC_ATTRS}
    DEPENDS
      "${GEN_IMPORT_DEP}"
      "${GEN_LOWER_SCRIPT}"
      buddy-opt
      ${GEN_EXTRA_DEPS}
    COMMENT
      "[generated-subgraphs] ${GEN_PATTERN} -> ${GEN_OUTPUT}"
    VERBATIM
  )
endfunction()

# ──────────────────────────────────────────────────────────────────────────────
# Runtime libraries a model package carries, as the release bundles do: every
# libmlir*.so* the LLVM build ships, plus libomp.
# ──────────────────────────────────────────────────────────────────────────────

# _buddy_order_runtime_deps(<out_var> <libs>...)
#
# The real paths of <libs>, without duplicates, each after the libraries of
# <libs> in its DT_NEEDED (mlir_c_runner_utils needs mlir_float16_utils and,
# since LLVM 22, mlir_apfloat_wrappers), otherwise in the order given.
function(_buddy_order_runtime_deps out_var)
  if(NOT CMAKE_READELF)
    find_program(CMAKE_READELF NAMES readelf llvm-readelf)
  endif()
  if(NOT CMAKE_READELF)
    message(FATAL_ERROR
      "Packing the runtime libraries of a model needs readelf "
      "(CMAKE_READELF) to order them by their DT_NEEDED entries.")
  endif()
  set(_libs)
  set(_names)
  foreach(_lib ${ARGN})
    get_filename_component(_lib_real "${_lib}" REALPATH)
    if(NOT _lib_real IN_LIST _libs)
      get_filename_component(_lib_name "${_lib_real}" NAME)
      list(APPEND _libs "${_lib_real}")
      list(APPEND _names "${_lib_name}")
    endif()
  endforeach()
  # _needs_<i>: the libraries of <libs> library <i> needs.
  set(_todo)
  set(_i 0)
  foreach(_lib ${_libs})
    execute_process(
      COMMAND "${CMAKE_READELF}" -d "${_lib}"
      OUTPUT_VARIABLE _dynamic
      RESULT_VARIABLE _result)
    if(NOT _result EQUAL 0)
      message(FATAL_ERROR "readelf -d failed on ${_lib}")
    endif()
    string(REGEX MATCHALL "Shared library: \\[[A-Za-z0-9_.+-]+\\]"
      _needed "${_dynamic}")
    set(_needs_${_i})
    foreach(_need ${_needed})
      string(REGEX REPLACE "^.*\\[(.*)\\]$" "\\1" _need "${_need}")
      if(_need IN_LIST _names)
        list(APPEND _needs_${_i} "${_need}")
      endif()
    endforeach()
    list(APPEND _todo ${_i})
    math(EXPR _i "${_i} + 1")
  endforeach()
  set(_ordered)
  set(_ordered_names)
  list(LENGTH _todo _left)
  while(_left GREATER 0)
    set(_next)
    foreach(_i ${_todo})
      set(_ready ON)
      foreach(_need ${_needs_${_i}})
        if(NOT _need IN_LIST _ordered_names)
          set(_ready OFF)
        endif()
      endforeach()
      if(_ready)
        list(GET _libs ${_i} _lib)
        list(GET _names ${_i} _lib_name)
        list(APPEND _ordered "${_lib}")
        list(APPEND _ordered_names "${_lib_name}")
      else()
        list(APPEND _next ${_i})
      endif()
    endforeach()
    list(LENGTH _next _next_left)
    if(_next_left EQUAL _left)
      message(FATAL_ERROR "Runtime libraries that need each other: ${_libs}")
    endif()
    set(_todo ${_next})
    set(_left ${_next_left})
  endwhile()
  set(${out_var} ${_ordered} PARENT_SCOPE)
endfunction()

# Copy <libs> next to the model, declare them as manifest runtime dependencies
# and add the copies to MDL_EXTRA_STAGE4_DEPS. The runtimes dlopen the
# dependencies in manifest order with RTLD_GLOBAL, which provides the
# DT_NEEDED entries of the later ones: the copies are not where the RPATH of
# a library points, so each is declared after the libraries it needs.
macro(_buddy_pack_runtime_deps)
  set(_packed)
  _buddy_order_runtime_deps(_ordered_deps ${ARGN})
  foreach(_lib_real ${_ordered_deps})
    get_filename_component(_lib_name "${_lib_real}" NAME)
    add_custom_command(
      OUTPUT "${BIN}/${_lib_name}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${_lib_real}" "${BIN}/${_lib_name}"
      DEPENDS "${_lib_real}"
      COMMENT "[${MDL_NAME}] Copying runtime dep ${_lib_name}"
      VERBATIM)
    list(APPEND _packed "${BIN}/${_lib_name}")
    list(APPEND MDL_GEN_MANIFEST_ARGS --dep-shared-lib "file:${_lib_name}")
  endforeach()
  list(APPEND MDL_EXTRA_STAGE4_DEPS ${_packed})
endmacro()

# The files of a local checkpoint directory that an import reads (config,
# weights and their index, tokenizer): an import depends on them, so that
# a checkpoint updated in place is imported again (import_model.py then
# decides from the weight manifest whether its weights can be reused).
# Re-globbed at build time, so added or removed files are seen as well.
function(_buddy_local_model_deps out_var model_dir)
  set(_deps)
  if(model_dir AND IS_DIRECTORY "${model_dir}")
    file(GLOB _deps CONFIGURE_DEPENDS
      "${model_dir}/config.json"
      "${model_dir}/*.safetensors"
      "${model_dir}/*.safetensors.index.json"
      "${model_dir}/pytorch_model*.bin"
      "${model_dir}/pytorch_model.bin.index.json"
      "${model_dir}/tokenizer.json"
      "${model_dir}/*/tokenizer.json" # Qwen4: tokenizer-compat/
      "${model_dir}/tokenizer_config.json")
  endif()
  set(${out_var} ${_deps} PARENT_SCOPE)
endfunction()

function(buddy_add_model)
  cmake_parse_arguments(
    MDL                                      # prefix
    ""                                       # flags
    "NAME;SPEC;RUNNER_SRC;RUNNER_PLUGIN_SRC;RUNNER_HDR;MODEL_PLUGIN_SRC;MODEL_PLUGIN_LIBRARY;HF_CONFIG;LOCAL_MODEL;BUILD_DIR;MLIR_DIR;NUM_THREADS;LLC_ATTRS;COMPILE_JOBS;TIERED_KV_CACHE;MODEL_KIND;IMPORT_SCRIPT;LOWER_SCRIPT;MANIFEST_SCRIPT;LOCAL_MODEL_ENV;MODEL_SO_NAME;TEMPLATE_PARTITION_CAPABLE;IMPORT_ABI;SESSION_SCRIPT"
    "EXTRA_SRCS;TIERED_CACHE_SIZES;ASSET_FILES;RUNTIME_LINK_LIBS;RISCV_RUNTIME_LINK_LIBS;SINGLE_FORWARD_STAGES;LOWER_ENV;IMPORT_PAYLOADS;IMPORT_DEPS;IMPORT_ENV;SESSION_ARGS" # multi-value
    ${ARGN}
  )

  if(NOT MDL_NAME OR NOT MDL_SPEC OR NOT MDL_RUNNER_SRC)
    message(FATAL_ERROR "buddy_add_model: NAME, SPEC and RUNNER_SRC are required")
  endif()

  # Models are configured before tools/frontend Python; without this,
  # Python3_EXECUTABLE is empty and ninja invokes *.py directly → Permission denied
  # when the script is not chmod +x.
  if(NOT Python3_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
  endif()

  set(BIN      "${CMAKE_CURRENT_BINARY_DIR}")
  set(GEN_DIR  "${BIN}/generated")

  # Platform detection for LLC
  set(_MDL_RISCV_MATTR "+m,+d,+v")
  if(BUDDY_RISCV_ENABLE_ZFH_ZVFH)
    string(APPEND _MDL_RISCV_MATTR ",+zfh,+zvfh")
  endif()
  if(IS_RVV_CROSSCOMPILE)
    set(MDL_LLC_ATTRS "-march=riscv64 -mattr=${_MDL_RISCV_MATTR} -mtriple=riscv64-unknown-linux-gnu")
  elseif(NOT MDL_LLC_ATTRS)
    if(HAVE_LOCAL_RVV)
      set(MDL_LLC_ATTRS "-march=riscv64 -mcpu=native -mattr=${_MDL_RISCV_MATTR}")
    else()
      set(MDL_LLC_ATTRS "-mcpu=native")
    endif()
  endif()
  # The VLEN of an RVV build is BUDDY_RISCV_VLEN's (buddy_rvv_vlen.cmake):
  # its VLEN options join the llc options, a model's LLC_ATTRS included,
  # which must not set one. A known VLEN lets LLVM map fixed-length vectors
  # onto whole registers.
  if(IS_RVV_CROSSCOMPILE OR HAVE_LOCAL_RVV)
    buddy_rvv_vlen_llc_attrs(MDL_LLC_ATTRS
      LLC_ATTRS "${MDL_LLC_ATTRS}"
      VLEN "${BUDDY_RISCV_VLEN}"
      CONTEXT "buddy_add_model (${MDL_NAME})")
  endif()

  if(NOT MDL_COMPILE_JOBS)
    set(MDL_COMPILE_JOBS 1)
  endif()
  if(NOT MDL_NUM_THREADS)
    set(MDL_NUM_THREADS 1)
  endif()
  separate_arguments(MDL_LLC_ATTRS_LIST UNIX_COMMAND "${MDL_LLC_ATTRS}")
  if(NOT MDL_MODEL_KIND)
    set(MDL_MODEL_KIND "llm_prefill_decode")
  endif()
  if(NOT MDL_MODEL_KIND STREQUAL "llm_prefill_decode" AND
     NOT MDL_MODEL_KIND STREQUAL "single_forward" AND
     NOT MDL_MODEL_KIND STREQUAL "qwen3_vl_multimodal")
    message(FATAL_ERROR
      "buddy_add_model (${MDL_NAME}): unsupported MODEL_KIND=${MDL_MODEL_KIND}")
  endif()
  if(NOT MDL_RUNNER_PLUGIN_SRC)
    set(MDL_RUNNER_PLUGIN_SRC "${MDL_RUNNER_SRC}")
  endif()
  if(NOT MDL_IMPORT_SCRIPT)
    set(MDL_IMPORT_SCRIPT "${BUDDY_CODEGEN_DIR}/import_model.py")
  endif()
  if(NOT MDL_MANIFEST_SCRIPT)
    set(MDL_MANIFEST_SCRIPT "${BUDDY_CODEGEN_DIR}/gen_manifest.py")
  endif()
  if(NOT MDL_LOCAL_MODEL_ENV)
    set(MDL_LOCAL_MODEL_ENV "DEEPSEEKR1_MODEL_PATH")
  endif()

  if(MDL_TIERED_KV_CACHE)
    set(MDL_TIERED_KV_CACHE ON)
  else()
    set(MDL_TIERED_KV_CACHE OFF)
  endif()
  if(MDL_TIERED_KV_CACHE AND NOT MDL_TIERED_CACHE_SIZES)
    set(MDL_TIERED_CACHE_SIZES 32 64 128 256 512 1024)
  endif()

  # llm_prefill_decode keeps the existing DeepSeek-style partitioned path.
  # Other model kinds opt in explicitly through TEMPLATE_PARTITION_CAPABLE.
  set(MDL_LAYER_PARTITION_SUPPORTED OFF)
  if(MDL_MODEL_KIND STREQUAL "llm_prefill_decode")
    set(MDL_LAYER_PARTITION_SUPPORTED ON)
  elseif(MDL_TEMPLATE_PARTITION_CAPABLE)
    set(MDL_LAYER_PARTITION_SUPPORTED ON)
  endif()

  set(MDL_LAYER_PARTITION OFF)
  if(MDL_LAYER_PARTITION_SUPPORTED AND
     BUDDY_MODEL_LAYER_PARTITION AND NOT MDL_BUILD_DIR)
    if(IS_RVV_CROSSCOMPILE)
      message(STATUS
        "[${MDL_NAME}] Layer partitioning is disabled for RVV cross-compilation.")
    elseif(MDL_MLIR_DIR AND
           NOT EXISTS "${MDL_MLIR_DIR}/layer_partitioned/partition_manifest.json")
      message(STATUS
        "[${MDL_NAME}] Layer partitioning is disabled because MLIR_DIR has no layer_partitioned manifest.")
    else()
      set(MDL_LAYER_PARTITION ON)
    endif()
  endif()

  # Spec fields that change what is linked:
  # - "arena": true (docs/ModelMemoryOptions.md): the model library gets
  #   runtime/arena/BuddyArena.c (Stage 3), which the session generated for
  #   llm_prefill_decode resets before each forward call;
  # - "variant": "w4g32" (docs/K3DeepSeekR1.md): the model library gets the
  #   generated kernels, k3_kernels.o, or with "kernels": "a210"
  #   (docs/A210DeepSeekR1.md) a210_kernels.o;
  # - "thread_pool": true (docs/ModelThreadPool.md): the model library gets
  #   runtime/threadpool/BuddyThreadPool.c instead of libomp;
  # - "prefill_ime": true (docs/K3DeepSeekR1.md): the model library gets the
  #   prefill tiles for the matrix engine of the K3 A100 cores,
  #   k3_kernels_ime.o, and runtime/spacemit/BuddySpacemitTcm.c for the
  #   SpacemiT TCM they read their activations from.
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import json,sys; s=json.load(open(sys.argv[1])); on=lambda k: 'ON' if s.get(k) is True else 'OFF'; print(on('arena') + ';' + str(s.get('variant', '')) + ';' + on('thread_pool') + ';' + on('prefill_ime') + ';' + str(s.get('kernels') or 'k3') + ';' + str(int(s.get('arena_prefault_mb', 0))) + ';' + on('ime') + ';' + str(s.get('verify_rows', 0)) + ';' + on('mtp'))"
            "${MDL_SPEC}"
    OUTPUT_VARIABLE _mdl_spec_fields
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _mdl_spec_result)
  if(NOT _mdl_spec_result EQUAL 0)
    message(FATAL_ERROR "buddy_add_model (${MDL_NAME}): cannot read ${MDL_SPEC}")
  endif()
  list(GET _mdl_spec_fields 0 MDL_ARENA)
  list(GET _mdl_spec_fields 1 MDL_VARIANT)
  list(GET _mdl_spec_fields 2 MDL_THREAD_POOL)
  list(GET _mdl_spec_fields 3 MDL_PREFILL_IME)
  list(GET _mdl_spec_fields 4 MDL_W4_KERNELS)
  list(GET _mdl_spec_fields 5 MDL_ARENA_PREFAULT_MB)
  list(GET _mdl_spec_fields 6 MDL_IME)
  list(GET _mdl_spec_fields 7 MDL_VERIFY_ROWS)
  list(GET _mdl_spec_fields 8 MDL_MTP)
  set(_mtp_graphs mtp_draft mtp_kv mtp_prefill)
  # The A210 kernels target RVV cores with VLEN 128 and Zvfh
  # (docs/A210DeepSeekR1.md): a RISC-V build for another exact VLEN assumes
  # vector lengths the A210 does not have, and without Zvfh the f16 weight
  # scales are not vectors. Host builds (tests on x86) are not affected.
  # Without BUDDY_RISCV_VLEN the build is a generic RVV one, valid on any
  # VLEN: the A210 kernels are fixed-length vectors with no VIR
  # (test_a210_w4_kernels.py), which llc lowers for any VLEN of at least 128
  # when it is not told an exact one; the model has no VLEN check then.
  if(MDL_VARIANT STREQUAL "w4g32" AND MDL_W4_KERNELS STREQUAL "a210" AND
     (IS_RVV_CROSSCOMPILE OR HAVE_LOCAL_RVV))
    if(BUDDY_RISCV_VLEN AND NOT BUDDY_RISCV_VLEN EQUAL 128)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): \"kernels\": \"a210\" targets VLEN "
        "128; BUDDY_RISCV_VLEN is ${BUDDY_RISCV_VLEN}.")
    endif()
    if(NOT BUDDY_RISCV_ENABLE_ZFH_ZVFH)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): \"kernels\": \"a210\" needs "
        "BUDDY_RISCV_ENABLE_ZFH_ZVFH=ON (the A210 cores have Zvfh).")
    endif()
  endif()
  # "prefill_ime" (LLM prefill) and "ime" (single_forward models whose
  # LOWER_SCRIPT compiles IME kernels, models/yolov8) target the SpacemiT K3.
  foreach(_ime_opt prefill_ime ime)
    string(TOUPPER "MDL_${_ime_opt}" _ime_var)
    if(${_ime_var} AND NOT IS_RVV_CROSSCOMPILE AND NOT HAVE_LOCAL_RVV)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): \"${_ime_opt}\" targets the "
        "SpacemiT K3 (RISC-V); build it with --is-rvv-crosscompile or on "
        "the board.")
    endif()
    # Their A100 code is for VLEN 1024 (A100_VLEN, which
    # compile_pipeline.a100_llc_args checks): the build's, BUDDY_RISCV_VLEN.
    if(${_ime_var} AND NOT "${BUDDY_RISCV_VLEN}" STREQUAL "1024")
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): \"${_ime_opt}\" needs the VLEN of "
        "the K3 A100 cores: BUDDY_RISCV_VLEN=1024; it is "
        "\"${BUDDY_RISCV_VLEN}\".")
    endif()
  endforeach()
  # The VLEN the model's RVV code is for, that of the final llc options
  # (buddy_rvv_vlen.cmake): every library that holds its code links
  # runtime/rvv/BuddyRvvVlen.c for it, which stops a process on a CPU of
  # another VLEN when the library loads.
  set(MDL_RVV_VLEN_OBJ "")
  set(MDL_RVV_VLEN_LINK_ARGS "")
  if(IS_RVV_CROSSCOMPILE OR HAVE_LOCAL_RVV)
    buddy_rvv_vlen_required(_mdl_rvv_vlen
      LLC_ATTRS "${MDL_LLC_ATTRS}"
      PYTHON "${Python3_EXECUTABLE}"
      CODEGEN_DIR "${BUDDY_CODEGEN_DIR}"
      CONTEXT "buddy_add_model (${MDL_NAME})")
    if(_mdl_rvv_vlen)
      set(_mdl_rvv_vlen_cc "${CMAKE_C_COMPILER}")
      if(IS_RVV_CROSSCOMPILE)
        # the compiler and options of stage 3 (below)
        set(_mdl_rvv_vlen_cc "${BUDDY_MLIR_BUILD_DIR}/../llvm/build/bin/clang"
          --target=riscv64-unknown-linux-gnu
          "--sysroot=${RISCV_GNU_TOOLCHAIN}/sysroot"
          "--gcc-toolchain=${RISCV_GNU_TOOLCHAIN}")
      endif()
      set(MDL_RVV_VLEN_OBJ "${BIN}/BuddyRvvVlen.o")
      set(MDL_RVV_VLEN_LINK_ARGS --extra-obj "${MDL_RVV_VLEN_OBJ}")
      add_custom_command(
        OUTPUT "${MDL_RVV_VLEN_OBJ}"
        COMMAND ${_mdl_rvv_vlen_cc} "-DBUDDY_RVV_VLEN=${_mdl_rvv_vlen}" -O2
                -fPIC -c "${BUDDY_SOURCE_DIR}/runtime/rvv/BuddyRvvVlen.c"
                -o "${MDL_RVV_VLEN_OBJ}"
        DEPENDS "${BUDDY_SOURCE_DIR}/runtime/rvv/BuddyRvvVlen.c" "${MDL_SPEC}"
        COMMENT "[${MDL_NAME}] Compiling BuddyRvvVlen.c (VLEN ${_mdl_rvv_vlen})"
        VERBATIM
      )
    endif()
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MDL_SPEC}")
  if(MDL_ARENA AND (NOT MDL_MODEL_KIND STREQUAL "llm_prefill_decode" OR
                    MDL_LAYER_PARTITION))
    message(FATAL_ERROR
      "buddy_add_model (${MDL_NAME}): \"arena\" needs MODEL_KIND "
      "llm_prefill_decode without layer partitioning.")
  endif()
  if(MDL_THREAD_POOL AND MDL_LAYER_PARTITION)
    message(FATAL_ERROR
      "buddy_add_model (${MDL_NAME}): \"thread_pool\" is not supported "
      "with layer partitioning.")
  endif()

  set(MDL_GEN_MANIFEST_ARGS)
  if(DEFINED BUDDY_PACKAGE_VERSION AND NOT BUDDY_PACKAGE_VERSION STREQUAL "")
    list(APPEND MDL_GEN_MANIFEST_ARGS --version "${BUDDY_PACKAGE_VERSION}")
  endif()
  set(MDL_EXTRA_STAGE4_DEPS)
  if(MDL_MODEL_PLUGIN_SRC AND NOT MDL_MODEL_PLUGIN_LIBRARY)
    set(MDL_MODEL_PLUGIN_LIBRARY "${MDL_NAME}_server.so")
  endif()
  if(MDL_MODEL_PLUGIN_LIBRARY)
    list(APPEND MDL_GEN_MANIFEST_ARGS
      --model-library "${MDL_MODEL_PLUGIN_LIBRARY}")
  endif()

  if(IS_RVV_CROSSCOMPILE)
    if(NOT RISCV_GNU_TOOLCHAIN)
      message(FATAL_ERROR
        "IS_RVV_CROSSCOMPILE=ON requires RISCV_GNU_TOOLCHAIN (toolchain root with sysroot).")
    endif()
    if(NOT RISCV_OMP_SHARED AND NOT MDL_THREAD_POOL)
      message(FATAL_ERROR
        "IS_RVV_CROSSCOMPILE=ON requires RISCV_OMP_SHARED (target OpenMP shared library path).")
    endif()
    if(NOT RISCV_MLIR_C_RUNNER_UTILS)
      message(FATAL_ERROR
        "IS_RVV_CROSSCOMPILE=ON requires RISCV_MLIR_C_RUNNER_UTILS (target mlir_c_runner_utils path).")
    endif()
    if(NOT EXISTS "${RISCV_LLVM_BUILD_DIR}/lib/libLLVMSupport.a")
      message(FATAL_ERROR
        "IS_RVV_CROSSCOMPILE=ON requires RISCV_LLVM_BUILD_DIR, a riscv64 LLVM "
        "build with lib/libLLVMSupport.a (the runtime plugins link it); "
        "got '${RISCV_LLVM_BUILD_DIR}'.")
    endif()
    if(MDL_MODEL_KIND STREQUAL "qwen3_vl_multimodal" OR MDL_RUNTIME_LINK_LIBS)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): IS_RVV_CROSSCOMPILE=ON does not build "
        "the plugins of this model for riscv64 (MODEL_KIND "
        "qwen3_vl_multimodal or RUNTIME_LINK_LIBS).")
    endif()

    # See "Runtime libraries a model package carries" above.
    get_filename_component(_mlir_runtime_dir "${RISCV_MLIR_C_RUNNER_UTILS}" DIRECTORY)
    file(GLOB _runtime_deps
      "${_mlir_runtime_dir}/libmlir*${CMAKE_SHARED_LIBRARY_SUFFIX}*")
    if(NOT MDL_THREAD_POOL)
      list(APPEND _runtime_deps "${RISCV_OMP_SHARED}")
    endif()
  elseif(NOT APPLE)
    file(GLOB _runtime_deps
      "${LLVM_LIBRARY_DIR}/libmlir*${CMAKE_SHARED_LIBRARY_SUFFIX}*")
    if(NOT MDL_THREAD_POOL)
      set(_host_omp "${BUDDY_OPENMP_RUNTIME_LIBRARY}")
      if(NOT _host_omp OR NOT EXISTS "${_host_omp}")
        get_filename_component(_host_llvm "${LLVM_LIBRARY_DIR}" DIRECTORY)
        set(_host_omp
          "${_host_llvm}/runtimes/runtimes-bins/openmp/runtime/src/libomp${CMAKE_SHARED_LIBRARY_SUFFIX}")
      endif()
      if(EXISTS "${_host_omp}")
        list(APPEND _runtime_deps "${_host_omp}")
      endif()
    endif()
  endif()

  if(_runtime_deps)
    _buddy_pack_runtime_deps(${_runtime_deps})
  endif()

  # ════════════════════════════════════════════════════════════════════════════
  # Part 0: Code generation (variant spec → config → C++ / MLIR manifest)
  # ════════════════════════════════════════════════════════════════════════════

  set(MDL_CUSTOM_QWEN3_VL OFF)
  if(MDL_MODEL_KIND STREQUAL "qwen3_vl_multimodal")
    if(NOT MDL_NAME STREQUAL "qwen3_vl")
      message(FATAL_ERROR
        "MODEL_KIND=qwen3_vl_multimodal is only valid for NAME=qwen3_vl")
    endif()
    if(NOT MDL_LOCAL_MODEL)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): MODEL_KIND=qwen3_vl_multimodal requires LOCAL_MODEL")
    endif()
    set(MDL_CUSTOM_QWEN3_VL ON)
  endif()

  set(GEN_CONFIG  "${GEN_DIR}/config.json")
  # Header under buddy/runtime/models/ so #include "buddy/runtime/models/ModelSession.h"
  # resolves with -I ${GEN_DIR} only (no checked-in copy under models/<name>/include).
  set(GEN_SESS_H  "${GEN_DIR}/buddy/runtime/models/ModelSession.h")
  set(GEN_SESS_CC "${GEN_DIR}/ModelSession.cpp")
  set(GEN_RHAL    "${GEN_DIR}/${MDL_NAME}.mlir")
  set(RUNNER_PLUGIN_NAME "${MDL_NAME}_runner.so")
  set(IMPORT_STAMP "${BIN}/.buddy_import_done")
  set(MODEL_PLUGIN_TARGET "")

  # ── gen_config.py ─────────────────────────────────────────────────────────
  if(MDL_MODEL_KIND STREQUAL "single_forward")
    set(GEN_CONFIG "${MDL_SPEC}")
    if(MDL_IMPORT_ABI)
      set(_import_abi "${BIN}/${MDL_IMPORT_ABI}")
      list(APPEND MDL_GEN_MANIFEST_ARGS --import-abi "${_import_abi}")
    endif()
  elseif(NOT MDL_CUSTOM_QWEN3_VL)
    set(GEN_CONFIG_CMD
      "${Python3_EXECUTABLE}" "${BUDDY_CODEGEN_DIR}/gen_config.py"
      --spec "${MDL_SPEC}" -o "${GEN_CONFIG}"
    )
    if(MDL_HF_CONFIG)
      list(APPEND GEN_CONFIG_CMD --hf-config "${MDL_HF_CONFIG}")
    endif()
    if(MDL_LOCAL_MODEL)
      list(PREPEND GEN_CONFIG_CMD ${CMAKE_COMMAND} -E env
        "${MDL_LOCAL_MODEL_ENV}=${MDL_LOCAL_MODEL}")
    endif()

    # and the HuggingFace config it reads, so that an edited one is read
    # again (the import depends on the config generated from it)
    set(_gen_config_deps "${MDL_SPEC}" "${BUDDY_CODEGEN_DIR}/gen_config.py")
    if(MDL_HF_CONFIG)
      list(APPEND _gen_config_deps "${MDL_HF_CONFIG}")
    elseif(MDL_LOCAL_MODEL AND EXISTS "${MDL_LOCAL_MODEL}/config.json")
      list(APPEND _gen_config_deps "${MDL_LOCAL_MODEL}/config.json")
    endif()

    add_custom_command(
      OUTPUT  "${GEN_CONFIG}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${GEN_DIR}"
      COMMAND ${GEN_CONFIG_CMD}
      DEPENDS ${_gen_config_deps}
      COMMENT "[${MDL_NAME}] Generating config.json from ${MDL_SPEC}"
      VERBATIM
    )
  endif()

  # ── gen_session.py ────────────────────────────────────────────────────────
  # SESSION_SCRIPT: a model's own session generator (models/qwen4_moe), run
  # after the import, whose outputs (SESSION_ARGS) it may read.
  if(MDL_SESSION_SCRIPT)
    if(NOT MDL_MODEL_KIND STREQUAL "llm_prefill_decode")
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): SESSION_SCRIPT needs MODEL_KIND "
        "llm_prefill_decode")
    endif()
    add_custom_command(
      OUTPUT  "${GEN_SESS_H}" "${GEN_SESS_CC}"
      COMMAND "${Python3_EXECUTABLE}" "${MDL_SESSION_SCRIPT}"
              --config "${GEN_CONFIG}" --output-dir "${GEN_DIR}"
              ${MDL_SESSION_ARGS}
      DEPENDS "${GEN_CONFIG}" "${MDL_SESSION_SCRIPT}" "${IMPORT_STAMP}"
      COMMENT "[${MDL_NAME}] Generating ModelSession.{h,cpp} (${MDL_SESSION_SCRIPT})"
      VERBATIM
    )
  elseif(NOT MDL_MODEL_KIND STREQUAL "single_forward" AND NOT MDL_CUSTOM_QWEN3_VL)
    add_custom_command(
      OUTPUT  "${GEN_SESS_H}" "${GEN_SESS_CC}"
      COMMAND "${Python3_EXECUTABLE}" "${BUDDY_CODEGEN_DIR}/gen_session.py"
              --config "${GEN_CONFIG}" --output-dir "${GEN_DIR}"
      DEPENDS "${GEN_CONFIG}" "${BUDDY_CODEGEN_DIR}/gen_session.py"
      COMMENT "[${MDL_NAME}] Generating ModelSession.{h,cpp}"
      VERBATIM
    )
  endif()

  # ── gen_manifest.py ───────────────────────────────────────────────────────
  if(MDL_MODEL_KIND STREQUAL "single_forward")
    add_custom_command(
      OUTPUT  "${GEN_RHAL}"
      COMMAND "${Python3_EXECUTABLE}" "${MDL_MANIFEST_SCRIPT}"
              --spec "${GEN_CONFIG}" -o "${GEN_RHAL}"
              --runner-library "${RUNNER_PLUGIN_NAME}"
              ${MDL_GEN_MANIFEST_ARGS}
      DEPENDS "${GEN_CONFIG}" "${MDL_MANIFEST_SCRIPT}" "${IMPORT_STAMP}" ${_import_abi}
      COMMENT "[${MDL_NAME}] Generating ${MDL_NAME}.mlir (RHAL manifest)"
      VERBATIM
    )
  elseif(NOT MDL_CUSTOM_QWEN3_VL)
    set(_mtp_manifest_deps)
    if(MDL_MTP)
      list(APPEND MDL_GEN_MANIFEST_ARGS --qwen4-abi "${BIN}/qwen4_abi.json")
      list(APPEND _mtp_manifest_deps "${IMPORT_STAMP}" "${BIN}/qwen4_abi.json")
    endif()
    add_custom_command(
      OUTPUT  "${GEN_RHAL}"
      COMMAND "${Python3_EXECUTABLE}" "${MDL_MANIFEST_SCRIPT}"
              --config "${GEN_CONFIG}" -o "${GEN_RHAL}"
              --runner-library "${RUNNER_PLUGIN_NAME}"
              ${MDL_GEN_MANIFEST_ARGS}
      DEPENDS "${GEN_CONFIG}" "${MDL_MANIFEST_SCRIPT}" ${_mtp_manifest_deps}
      COMMENT "[${MDL_NAME}] Generating ${MDL_NAME}.mlir (RHAL manifest)"
      VERBATIM
    )
  endif()

  # ════════════════════════════════════════════════════════════════════════════
  # Part 1: Runtime static library
  # ════════════════════════════════════════════════════════════════════════════

  set(LIB_TARGET "buddy_models_${MDL_NAME}")

  set(MDL_RUNTIME_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/${MDL_RUNNER_SRC}")
  if(NOT MDL_MODEL_KIND STREQUAL "single_forward" AND NOT MDL_CUSTOM_QWEN3_VL)
    list(PREPEND MDL_RUNTIME_SOURCES "${GEN_SESS_CC}")
  endif()
  list(APPEND MDL_RUNTIME_SOURCES ${MDL_EXTRA_SRCS})
  add_library(${LIB_TARGET} STATIC ${MDL_RUNTIME_SOURCES})

  target_include_directories(${LIB_TARGET} PUBLIC
    "${GEN_DIR}"
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${BUDDY_SOURCE_DIR}/frontend/Interfaces>
    $<BUILD_INTERFACE:${BUDDY_BINARY_DIR}/frontend/Interfaces>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/buddy-mlir>
  )
  target_compile_features(${LIB_TARGET} PUBLIC cxx_std_17)
  target_link_libraries(${LIB_TARGET} PUBLIC
    buddy_runtime_core
    ${CMAKE_DL_LIBS}
    LLVMSupport
    ${MDL_RUNTIME_LINK_LIBS}
  )
  if(NOT MDL_MODEL_KIND STREQUAL "single_forward")
    target_link_libraries(${LIB_TARGET} PUBLIC buddy_runtime_llm)
  endif()
  # Target-only runtime libraries cannot satisfy host links. Keep the host
  # targets for their source and include properties, but do not install them.
  set(_rvv_runtime_only OFF)
  if(IS_RVV_CROSSCOMPILE AND MDL_RISCV_RUNTIME_LINK_LIBS)
    set(_rvv_runtime_only ON)
  else()
    install(FILES ${MDL_RUNNER_SRC}
      DESTINATION include/buddy-mlir/buddy/runtime/models/
      COMPONENT buddy_runtime
    )
    if(MDL_RUNNER_HDR)
      install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${MDL_RUNNER_HDR}"
        DESTINATION include/buddy-mlir/buddy/runtime/models/
        COMPONENT buddy_runtime
      )
    endif()
    install(TARGETS ${LIB_TARGET}
      EXPORT BuddyMLIRTargets
      COMPONENT buddy_runtime
    )
  endif()

  set(RUNNER_PLUGIN_TARGET "buddy_models_${MDL_NAME}_runner")
  add_library(${RUNNER_PLUGIN_TARGET} SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/${MDL_RUNNER_PLUGIN_SRC}"
  )
  set_target_properties(${RUNNER_PLUGIN_TARGET} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${BIN}"
    RUNTIME_OUTPUT_DIRECTORY "${BIN}"
    OUTPUT_NAME "${MDL_NAME}_runner"
    PREFIX ""
  )
  target_link_libraries(${RUNNER_PLUGIN_TARGET} PRIVATE ${LIB_TARGET})
  target_compile_features(${RUNNER_PLUGIN_TARGET} PRIVATE cxx_std_17)

  # Qwen3-VL has a custom packaging path, so create the model plugin before
  # that path returns instead of relying on the generic branch below.
  if(MDL_CUSTOM_QWEN3_VL)
    set(MODEL_PLUGIN_TARGET "")
    if(MDL_MODEL_PLUGIN_SRC)
      set(MODEL_PLUGIN_TARGET "buddy_models_${MDL_NAME}_server")
      add_library(${MODEL_PLUGIN_TARGET} SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/${MDL_MODEL_PLUGIN_SRC}")
      set_target_properties(${MODEL_PLUGIN_TARGET} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${BIN}"
        RUNTIME_OUTPUT_DIRECTORY "${BIN}"
        OUTPUT_NAME "${MDL_NAME}_server"
        PREFIX "")
      target_link_libraries(${MODEL_PLUGIN_TARGET} PRIVATE ${LIB_TARGET})
      target_compile_features(${MODEL_PLUGIN_TARGET} PRIVATE cxx_std_17)
      install(TARGETS ${MODEL_PLUGIN_TARGET} EXPORT BuddyMLIRTargets COMPONENT buddy_runtime)
    endif()

  endif()
  if(MDL_CUSTOM_QWEN3_VL)
    set(_Q_CG  "${CMAKE_CURRENT_SOURCE_DIR}/codegen")
    set(_Q_CODEGEN "${_Q_CG}/qwen3_vl_codegen.py")
    set(_Q_ART "${BIN}/artifacts")
    set(_Q_VIS "${_Q_ART}/vision")
    set(_Q_DEC "${_Q_ART}/decoder_rt")
    set(_Q_OMP "${LLVM_BINARY_DIR}/runtimes/runtimes-bins/openmp/runtime/src")
    set(_Q_TEST_IMG "${CMAKE_CURRENT_SOURCE_DIR}/test_text.png")
    set(_Q_PYTHONPATH "${CMAKE_BINARY_DIR}/python_packages")
    if(DEFINED ENV{PYTHONPATH})
      set(_Q_PYTHONPATH "${_Q_PYTHONPATH}:$ENV{PYTHONPATH}")
    endif()
    if(BUDDY_RAX_EMBED_PAYLOAD)
      set(_Q_RAX_EMBED_PAYLOAD ON)
    else()
      set(_Q_RAX_EMBED_PAYLOAD OFF)
    endif()

    set(_Q_ENV
      BUDDY_MLIR_BUILD_DIR=${CMAKE_BINARY_DIR}
      LLVM_MLIR_BUILD_DIR=${LLVM_BINARY_DIR}
      PYTHONPATH=${_Q_PYTHONPATH}
      CUDA_VISIBLE_DEVICES=
      QWEN3_VL_OUT_DIR=${_Q_ART}
      QWEN3_VL_PKG=${BIN}
      QWEN3_VL_SPEC=${MDL_SPEC}
      BUDDY_PACKAGE_VERSION=${BUDDY_PACKAGE_VERSION}
      BUDDY_RAX_EMBED_PAYLOAD=${_Q_RAX_EMBED_PAYLOAD}
      QWEN3_VL_MODEL_PATH=${MDL_LOCAL_MODEL})

    if(MODEL_PLUGIN_TARGET)
      list(APPEND _Q_ENV QWEN3_VL_MODEL_SO=$<TARGET_FILE:${MODEL_PLUGIN_TARGET}>)
    endif()

    set(_Q_IMPORT_ARGS)
    if(MDL_LAYER_PARTITION)
      list(APPEND _Q_IMPORT_ARGS --experimental-template-partitioned)
      set(_Q_VIS_MLIR "${_Q_VIS}/layer_partitioned")
      set(_Q_DEC_MLIR "${_Q_DEC}/layer_partitioned")
    else()
      set(_Q_VIS_MLIR "${_Q_VIS}")
      set(_Q_DEC_MLIR "${_Q_DEC}")
    endif()

    set(_Q_IMPORT_STAMP "${_Q_ART}/.buddy_import_done")
    if(MDL_LAYER_PARTITION)
      set(_Q_IMPORT_BYPRODUCTS
        "${_Q_VIS_MLIR}/vision_forward.mlir"
        "${_Q_VIS_MLIR}/partition_manifest.json"
        "${_Q_VIS}/vision_arg0.data"
        "${_Q_DEC_MLIR}/decoder_forward.mlir"
        "${_Q_DEC_MLIR}/partition_manifest.json"
        "${_Q_DEC}/decoder_arg0.data"
        "${_Q_DEC}/embed_table.bin")
    else()
      set(_Q_IMPORT_BYPRODUCTS
        "${_Q_VIS}/vision_forward.mlir"
        "${_Q_VIS}/vision_subgraph0.mlir"
        "${_Q_VIS}/vision_arg0.data"
        "${_Q_DEC}/decoder_forward.mlir"
        "${_Q_DEC}/decoder_subgraph0.mlir"
        "${_Q_DEC}/decoder_arg0.data"
        "${_Q_DEC}/embed_table.bin")
    endif()

    add_custom_command(
      OUTPUT "${_Q_IMPORT_STAMP}"
      BYPRODUCTS ${_Q_IMPORT_BYPRODUCTS}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_Q_ART}"
      COMMAND ${CMAKE_COMMAND} -E env ${_Q_ENV}
              ${Python3_EXECUTABLE} ${BUDDY_CODEGEN_DIR}/import_model.py
              --config ${MDL_SPEC} --output-dir ${BIN}
              ${_Q_IMPORT_ARGS}
      COMMAND ${CMAKE_COMMAND} -E touch "${_Q_IMPORT_STAMP}"
      DEPENDS
        ${_Q_CODEGEN}
        ${BUDDY_CODEGEN_DIR}/import_model.py
        ${MDL_SPEC}
        ${_Q_TEST_IMG}
      COMMENT "[${MDL_NAME}] Stage 1: importing Qwen3-VL vision/decoder"
      VERBATIM)

    function(_buddy_qwen3vl_obj dir name)
      add_custom_command(
        OUTPUT ${dir}/${name}.o
        COMMAND bash ${_Q_CG}/lower_to_obj.sh
                $<TARGET_FILE:buddy-opt> ${LLVM_TOOLS_BINARY_DIR}
                ${dir}/${name}.mlir ${dir}/${name}.o
                ${MDL_NUM_THREADS} ${MDL_LLC_ATTRS_LIST}
        DEPENDS
          ${dir}/${name}.mlir
          ${_Q_IMPORT_STAMP}
          ${_Q_CG}/lower_to_obj.sh
          buddy-opt
        COMMENT "[${MDL_NAME}] Stage 2: compiling ${name}.mlir"
        VERBATIM)
    endfunction()

    _buddy_qwen3vl_obj(${_Q_VIS_MLIR} vision_forward)
    _buddy_qwen3vl_obj(${_Q_DEC_MLIR} decoder_forward)

    if(MDL_LAYER_PARTITION)
      _buddy_compile_generated_subgraphs(
        OUTPUT "${_Q_VIS_MLIR}/vision_subgraphs.o"
        MLIR_DIR "${_Q_VIS_MLIR}"
        PATTERN "vision_subgraph0_forward_*.mlir"
        LOWER_SCRIPT "${_Q_CG}/lower_to_obj.sh"
        IMPORT_DEP "${_Q_IMPORT_STAMP}"
        NUM_THREADS "${MDL_NUM_THREADS}"
        LLC_ATTRS ${MDL_LLC_ATTRS_LIST}
      )
      _buddy_compile_generated_subgraphs(
        OUTPUT "${_Q_DEC_MLIR}/decoder_subgraphs.o"
        MLIR_DIR "${_Q_DEC_MLIR}"
        PATTERN "decoder_subgraph0_forward_*.mlir"
        LOWER_SCRIPT "${_Q_CG}/lower_to_obj.sh"
        IMPORT_DEP "${_Q_IMPORT_STAMP}"
        NUM_THREADS "${MDL_NUM_THREADS}"
        LLC_ATTRS ${MDL_LLC_ATTRS_LIST}
      )
      set(_Q_VIS_COMPUTE_OBJ "${_Q_VIS_MLIR}/vision_subgraphs.o")
      set(_Q_DEC_COMPUTE_OBJ "${_Q_DEC_MLIR}/decoder_subgraphs.o")
    else()
      _buddy_qwen3vl_obj(${_Q_VIS} vision_subgraph0)
      _buddy_qwen3vl_obj(${_Q_DEC} decoder_subgraph0)
      set(_Q_VIS_COMPUTE_OBJ "${_Q_VIS}/vision_subgraph0.o")
      set(_Q_DEC_COMPUTE_OBJ "${_Q_DEC}/decoder_subgraph0.o")
    endif()

    function(_buddy_qwen3vl_shim out src obj1 obj2)
      add_custom_command(
        OUTPUT ${out}
        COMMAND ${CMAKE_CXX_COMPILER} -shared -fPIC -std=c++17 -O2
                -I${BUDDY_SOURCE_DIR}/frontend/Interfaces
                ${src} ${obj1} ${obj2} ${MDL_RVV_VLEN_OBJ}
                -L${LLVM_LIBRARY_DIR} -lmlir_c_runner_utils -L${_Q_OMP} -lomp
                -Wl,-rpath,${LLVM_LIBRARY_DIR} -Wl,-rpath,${_Q_OMP} -o ${out}
        DEPENDS ${src} ${obj1} ${obj2} ${MDL_RVV_VLEN_OBJ}
        COMMENT "[${MDL_NAME}] Stage 3: linking ${out}"
        VERBATIM)
    endfunction()
    _buddy_qwen3vl_shim(
      ${_Q_VIS}/vision_shim.so
      ${_Q_CG}/vision_shim.cpp
      ${_Q_VIS_MLIR}/vision_forward.o
      ${_Q_VIS_COMPUTE_OBJ})
    _buddy_qwen3vl_shim(
      ${_Q_DEC}/decoder_shim.so
      ${_Q_CG}/decoder_shim.cpp
      ${_Q_DEC_MLIR}/decoder_forward.o
      ${_Q_DEC_COMPUTE_OBJ})

    set(MODEL_RAX "${BIN}/${MDL_NAME}.rax")
    add_custom_command(
      OUTPUT ${MODEL_RAX}
      COMMAND ${CMAKE_COMMAND} -E env ${_Q_ENV}
              RAX_PACK=$<TARGET_FILE:rax-pack>
              QWEN3_VL_RUNNER_SO=$<TARGET_FILE:${RUNNER_PLUGIN_TARGET}>
              ${Python3_EXECUTABLE} ${_Q_CODEGEN} stage
      DEPENDS ${_Q_CODEGEN}
              ${_Q_VIS}/vision_shim.so ${_Q_DEC}/decoder_shim.so
              ${_Q_VIS}/vision_arg0.data ${_Q_DEC}/decoder_arg0.data
              ${_Q_DEC}/embed_table.bin ${RUNNER_PLUGIN_TARGET} rax-pack
              ${MODEL_PLUGIN_TARGET}
      COMMENT "[${MDL_NAME}] Stage 4: packing ${MDL_NAME}.rax"
      VERBATIM)

    add_custom_target(${MDL_NAME}_rax
      DEPENDS ${MODEL_RAX}
      COMMENT "${MDL_NAME}.rax → ${BIN}")
    return()
  endif()

  if(MDL_MODEL_PLUGIN_SRC)
    set(MODEL_PLUGIN_TARGET "buddy_models_${MDL_NAME}_server")
    add_library(${MODEL_PLUGIN_TARGET} SHARED
      "${CMAKE_CURRENT_SOURCE_DIR}/${MDL_MODEL_PLUGIN_SRC}")
    set_target_properties(${MODEL_PLUGIN_TARGET} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${BIN}"
      RUNTIME_OUTPUT_DIRECTORY "${BIN}"
      OUTPUT_NAME "${MDL_NAME}_server"
      PREFIX "")
    target_link_libraries(${MODEL_PLUGIN_TARGET} PRIVATE ${LIB_TARGET})
    target_compile_features(${MODEL_PLUGIN_TARGET} PRIVATE cxx_std_17)
    if(NOT _rvv_runtime_only)
      install(TARGETS ${MODEL_PLUGIN_TARGET}
        EXPORT BuddyMLIRTargets COMPONENT buddy_runtime)
    endif()
  endif()

  if(IS_RVV_CROSSCOMPILE)
    _buddy_rvv_cross_plugins(
      ${RUNNER_PLUGIN_TARGET}
      ${MODEL_PLUGIN_TARGET})
    if(_rvv_runtime_only)
      set_target_properties(${LIB_TARGET} ${RUNNER_PLUGIN_TARGET} ${MODEL_PLUGIN_TARGET}
        PROPERTIES EXCLUDE_FROM_ALL TRUE)
      add_custom_target(${MDL_NAME}_rvv_plugins ALL DEPENDS ${_BUDDY_RVV_PLUGIN_FILES})
    endif()
    list(APPEND MDL_EXTRA_STAGE4_DEPS ${_BUDDY_RVV_PLUGIN_FILES})
  endif()

  # Part 2: Model compilation pipeline (MLIR → .o → .so)
  #
  # Rough pipe (same as legacy dsr1_* macros): buddy-opt → mlir-opt (TOSA) →
  # buddy-opt (bufferize, vectorize, lower) → mlir-translate → llvm-as → llc → .o
  # Subgraph / decode file naming and extra flags are handled in compile_pipeline.py.
  # ════════════════════════════════════════════════════════════════════════════

  if(MDL_MODEL_SO_NAME)
    set(MODEL_SO_BASENAME "${MDL_MODEL_SO_NAME}")
  else()
    set(MODEL_SO_BASENAME "${MDL_NAME}_model.so")
  endif()
  set(MODEL_SO "${BIN}/${MODEL_SO_BASENAME}")

  set(OBJ_FILES)
  set(MLIR_COMPILE_DEPS)
  if(MDL_MODEL_KIND STREQUAL "single_forward")
    if(MDL_SINGLE_FORWARD_STAGES)
      if(NOT MDL_LOWER_SCRIPT OR MDL_LAYER_PARTITION)
        message(FATAL_ERROR "Named stages require LOWER_SCRIPT and cannot use layer partitioning")
      endif()
      foreach(_stage ${MDL_SINGLE_FORWARD_STAGES})
        list(APPEND OBJ_FILES
          "${BIN}/${_stage}_forward.o"
          "${BIN}/${_stage}_subgraph.o")
      endforeach()
    elseif(MDL_LAYER_PARTITION)
      list(APPEND OBJ_FILES
        "${BIN}/layer_partitioned/forward.o"
        "${BIN}/layer_partitioned/subgraphs.o")
    else()
      list(APPEND OBJ_FILES
        "${BIN}/forward.o"
        "${BIN}/subgraph0.o")
    endif()
  elseif(MDL_TIERED_KV_CACHE)
    foreach(CACHE_SIZE ${MDL_TIERED_CACHE_SIZES})
      list(APPEND OBJ_FILES
        "${BIN}/forward_prefill_${CACHE_SIZE}.o"
        "${BIN}/subgraph_prefill_${CACHE_SIZE}.o"
        "${BIN}/forward_decode_${CACHE_SIZE}.o"
        "${BIN}/subgraph_decode_${CACHE_SIZE}.o")
    endforeach()
  else()
    list(APPEND OBJ_FILES
      "${BIN}/forward_prefill.o"
      "${BIN}/subgraph_prefill.o"
      "${BIN}/forward_decode.o"
      "${BIN}/subgraph_decode.o")
    if(MDL_VERIFY_ROWS)
      list(APPEND OBJ_FILES "${BIN}/forward_verify.o" "${BIN}/subgraph_verify.o")
    endif()
    if(MDL_MTP)
      foreach(_graph IN LISTS _mtp_graphs)
        list(APPEND OBJ_FILES "${BIN}/forward_${_graph}.o" "${BIN}/subgraph_${_graph}.o")
      endforeach()
    endif()
    if(MDL_VARIANT STREQUAL "w4g32")
      list(APPEND OBJ_FILES "${BIN}/${MDL_W4_KERNELS}_kernels.o")
    endif()
    if(MDL_PREFILL_IME OR MDL_MTP)
      list(APPEND OBJ_FILES "${BIN}/k3_kernels_ime.o")
    endif()
  endif()

  if(MDL_MODEL_KIND STREQUAL "single_forward")
    if(NOT BUDDY_MLIR_ENABLE_PYTHON_PACKAGES)
      message(FATAL_ERROR
        "buddy_add_model (${MDL_NAME}): PyTorch→MLIR import needs the Buddy Python package under "
        "build/python_packages. Re-configure with:\n"
        "  -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON\n"
        "tools/buddy-codegen/build_model.py passes this by default.")
    endif()

    # Model trees sync buddy.compiler locally, while buddy_mlir's native
    # extension is built in the host Buddy tree. Put both roots on PYTHONPATH.
    set(BUDDY_PY_PKG_ROOT "${CMAKE_BINARY_DIR}/python_packages")
    if(DEFINED BUDDY_MLIR_BUILD_DIR
       AND IS_DIRECTORY "${BUDDY_MLIR_BUILD_DIR}/python_packages")
      set(BUDDY_PY_PKG_ROOT
        "${BUDDY_PY_PKG_ROOT}:${BUDDY_MLIR_BUILD_DIR}/python_packages")
    endif()
    set(IMPORT_DEPS "${GEN_CONFIG}" "${MDL_IMPORT_SCRIPT}" ${MDL_IMPORT_DEPS})
    _buddy_local_model_deps(_local_model_deps "${MDL_LOCAL_MODEL}")
    list(APPEND IMPORT_DEPS ${_local_model_deps})
    if(TARGET python-package-buddy)
      list(APPEND IMPORT_DEPS python-package-buddy)
    endif()
    if(MDL_LOCAL_MODEL)
      set(_IMPORT_ENV ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${BUDDY_PY_PKG_ROOT}"
        "${MDL_LOCAL_MODEL_ENV}=${MDL_LOCAL_MODEL}")
    else()
      set(_IMPORT_ENV ${CMAKE_COMMAND} -E env "PYTHONPATH=${BUDDY_PY_PKG_ROOT}")
    endif()

    list(APPEND _IMPORT_ENV ${MDL_IMPORT_ENV})

    set(_SINGLE_FORWARD_IMPORT_ARGS)
    if(MDL_SINGLE_FORWARD_STAGES)
      set(_SINGLE_FORWARD_BYPRODUCTS "${BIN}/arg0.data")
      foreach(_stage ${MDL_SINGLE_FORWARD_STAGES})
        list(APPEND _SINGLE_FORWARD_BYPRODUCTS
          "${BIN}/${_stage}_forward.mlir"
          "${BIN}/${_stage}_subgraph.mlir")
      endforeach()
    elseif(MDL_LAYER_PARTITION)
      list(APPEND _SINGLE_FORWARD_IMPORT_ARGS
        --experimental-template-partitioned)
      set(_SINGLE_FORWARD_MLIR_DIR "${BIN}/layer_partitioned")
      set(_SINGLE_FORWARD_BYPRODUCTS
        "${BIN}/layer_partitioned/forward.mlir"
        "${BIN}/layer_partitioned/partition_manifest.json"
        "${BIN}/arg0.data")
    else()
      set(_SINGLE_FORWARD_MLIR_DIR "${BIN}")
      set(_SINGLE_FORWARD_BYPRODUCTS
        "${BIN}/forward.mlir"
        "${BIN}/subgraph0.mlir"
        "${BIN}/arg0.data")
    endif()

    foreach(_payload IN LISTS MDL_IMPORT_PAYLOADS)
      list(APPEND _SINGLE_FORWARD_BYPRODUCTS "${BIN}/${_payload}")
      list(APPEND MDL_EXTRA_STAGE4_DEPS "${BIN}/${_payload}")
    endforeach()

    add_custom_command(
      OUTPUT "${IMPORT_STAMP}"
      BYPRODUCTS ${_SINGLE_FORWARD_BYPRODUCTS} ${_import_abi}
      COMMAND ${_IMPORT_ENV}
              "${Python3_EXECUTABLE}" "${MDL_IMPORT_SCRIPT}"
              --spec "${GEN_CONFIG}" --output-dir "${BIN}"
              ${_SINGLE_FORWARD_IMPORT_ARGS}
      COMMAND "${CMAKE_COMMAND}" -E touch "${IMPORT_STAMP}"
      DEPENDS ${IMPORT_DEPS}
      COMMENT "[${MDL_NAME}] Stage 1: importing single-forward model -> MLIR + weights"
      VERBATIM
    )

    if(NOT MDL_SINGLE_FORWARD_STAGES)
      add_custom_command(
        OUTPUT "${_SINGLE_FORWARD_MLIR_DIR}/forward.o"
        COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
                  "${_SINGLE_FORWARD_MLIR_DIR}/forward.mlir"
                  -pass-pipeline "builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith), empty-tensor-to-alloc-tensor, convert-elementwise-to-linalg)" |
                ${BUDDY_BINARY_DIR}/buddy-opt
                  -pass-pipeline "builtin.module(func.func(buffer-deallocation-simplification, convert-linalg-to-loops),matmul-parallel-vectorization-optimize, batchmatmul-optimize, eliminate-empty-tensors, func.func(llvm-request-c-wrappers),convert-scf-to-openmp, convert-openmp-to-llvm, convert-math-to-llvm, convert-math-to-libm, convert-scf-to-cf,  convert-arith-to-llvm, expand-strided-metadata, finalize-memref-to-llvm, convert-func-to-llvm, reconcile-unrealized-casts)" |
                ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir |
                ${LLVM_TOOLS_BINARY_DIR}/llvm-as |
                ${LLVM_TOOLS_BINARY_DIR}/llc -filetype=obj -relocation-model=pic
                  ${MDL_LLC_ATTRS_LIST}
                  -O0 -o "${_SINGLE_FORWARD_MLIR_DIR}/forward.o"
        DEPENDS "${IMPORT_STAMP}" buddy-opt
          ${LLVM_TOOLS_BINARY_DIR}/llc
        COMMENT "[${MDL_NAME}] Stage 2: forward.mlir -> forward.o"
        VERBATIM)
    endif()

    if(MDL_SINGLE_FORWARD_STAGES)
      foreach(_stage IN LISTS MDL_SINGLE_FORWARD_STAGES)
        foreach(_kind forward subgraph)
          set(_name "${_stage}_${_kind}")
          add_custom_command(
            OUTPUT "${BIN}/${_name}.o"
            COMMAND ${CMAKE_COMMAND} -E env "PYTHON=${Python3_EXECUTABLE}"
                    "BUDDY_STAGE=${_stage}" "BUDDY_GRAPH_KIND=${_kind}"
                    ${MDL_LOWER_ENV} bash "${MDL_LOWER_SCRIPT}"
                    "${BUDDY_BINARY_DIR}/buddy-opt" "${LLVM_TOOLS_BINARY_DIR}"
                    "${BIN}/${_name}.mlir" "${BIN}/${_name}.o"
                    "${MDL_NUM_THREADS}" ${MDL_LLC_ATTRS_LIST}
            DEPENDS "${IMPORT_STAMP}" "${MDL_LOWER_SCRIPT}"
                    "${BUDDY_CODEGEN_DIR}/compile_pipeline.py"
                    buddy-opt buddy-translate ${LLVM_TOOLS_BINARY_DIR}/llc
            COMMENT "[${MDL_NAME}] Compiling ${_name}"
            VERBATIM)
        endforeach()
      endforeach()
    elseif(MDL_LAYER_PARTITION)
      get_filename_component(
        _SINGLE_FORWARD_CODEGEN_DIR
        "${MDL_IMPORT_SCRIPT}"
        DIRECTORY)
      _buddy_compile_generated_subgraphs(
        OUTPUT "${BIN}/layer_partitioned/subgraphs.o"
        MLIR_DIR "${BIN}/layer_partitioned"
        PATTERN "subgraph0_forward_*.mlir"
        LOWER_SCRIPT "${_SINGLE_FORWARD_CODEGEN_DIR}/lower_to_obj.sh"
        IMPORT_DEP "${IMPORT_STAMP}"
        NUM_THREADS "${MDL_NUM_THREADS}"
        LLC_ATTRS ${MDL_LLC_ATTRS_LIST}
      )
    elseif(MDL_LOWER_SCRIPT)
      add_custom_command(
        OUTPUT "${BIN}/subgraph0.o"
        COMMAND ${CMAKE_COMMAND} -E env "PYTHON=${Python3_EXECUTABLE}"
                ${MDL_LOWER_ENV} bash "${MDL_LOWER_SCRIPT}"
                "${BUDDY_BINARY_DIR}/buddy-opt" "${LLVM_TOOLS_BINARY_DIR}"
                "${BIN}/subgraph0.mlir" "${BIN}/subgraph0.o"
                "${MDL_NUM_THREADS}" ${MDL_LLC_ATTRS_LIST}
        DEPENDS "${IMPORT_STAMP}" "${MDL_LOWER_SCRIPT}"
          "${BUDDY_CODEGEN_DIR}/compile_pipeline.py" buddy-opt buddy-translate
          ${LLVM_TOOLS_BINARY_DIR}/llc
        COMMENT "[${MDL_NAME}] Stage 2: subgraph0.mlir -> subgraph0.o (${MDL_LOWER_SCRIPT})"
        VERBATIM)
    else()
      add_custom_command(
        OUTPUT "${BIN}/subgraph0.o"
        COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-opt "${BIN}/subgraph0.mlir"
                  -pass-pipeline "builtin.module(func.func(tosa-to-linalg-named, tosa-to-linalg, tosa-to-tensor, tosa-to-arith))" |
                ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
                  -test-linalg-transform-patterns=test-decompose-pad-tensor |
                ${BUDDY_BINARY_DIR}/buddy-opt
                  -arith-expand
                  -eliminate-empty-tensors
                  -convert-elementwise-to-linalg
                  -empty-tensor-to-alloc-tensor
                  -one-shot-bufferize=bufferize-function-boundaries
                  -ownership-based-buffer-deallocation
                  -buffer-deallocation-simplification
                  -bufferization-lower-deallocations
                  -matmul-parallel-vectorization-optimize
                  -convert-linalg-to-affine-loops
                  -affine-loop-fusion
                  -affine-parallelize
                  -lower-affine
                  -convert-scf-to-openmp
                  -convert-linalg-to-loops
                  -convert-vector-to-scf
                  -expand-strided-metadata
                  -lower-affine
                  -cse
                  -convert-vector-to-llvm
                  -memref-expand
                  -convert-arith-to-llvm
                  -finalize-memref-to-llvm
                  -convert-scf-to-cf
                  -convert-cf-to-llvm
                  -llvm-request-c-wrappers
                  -convert-openmp-to-llvm
                  -convert-arith-to-llvm
                  -convert-math-to-llvm
                  -convert-math-to-libm
                  -convert-func-to-llvm
                  -reconcile-unrealized-casts |
                ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir |
                ${LLVM_TOOLS_BINARY_DIR}/llvm-as |
                ${LLVM_TOOLS_BINARY_DIR}/llc -filetype=obj
                  -relocation-model=pic ${MDL_LLC_ATTRS_LIST}
                  -O3 -o "${BIN}/subgraph0.o"
        DEPENDS "${IMPORT_STAMP}" buddy-opt
          ${LLVM_TOOLS_BINARY_DIR}/llc
        COMMENT "[${MDL_NAME}] Stage 2: subgraph0.mlir -> subgraph0.o"
        VERBATIM)
    endif()

  elseif(MDL_BUILD_DIR)
    # ── Mode A: pre-built .o ───────────────────────────────────────────────
    set(OBJ_FILES)
    if(MDL_TIERED_KV_CACHE)
      foreach(CACHE_SIZE ${MDL_TIERED_CACHE_SIZES})
        list(APPEND OBJ_FILES
          "${MDL_BUILD_DIR}/forward_prefill_${CACHE_SIZE}.o"
          "${MDL_BUILD_DIR}/subgraph_prefill_${CACHE_SIZE}.o"
          "${MDL_BUILD_DIR}/forward_decode_${CACHE_SIZE}.o"
          "${MDL_BUILD_DIR}/subgraph_decode_${CACHE_SIZE}.o")
      endforeach()
    else()
      list(APPEND OBJ_FILES
        "${MDL_BUILD_DIR}/forward_prefill.o"
        "${MDL_BUILD_DIR}/subgraph_prefill.o"
        "${MDL_BUILD_DIR}/forward_decode.o"
        "${MDL_BUILD_DIR}/subgraph_decode.o")
      if(MDL_VERIFY_ROWS)
        list(APPEND OBJ_FILES
          "${MDL_BUILD_DIR}/forward_verify.o" "${MDL_BUILD_DIR}/subgraph_verify.o")
      endif()
      if(MDL_MTP)
        foreach(_graph IN LISTS _mtp_graphs)
          list(APPEND OBJ_FILES
            "${MDL_BUILD_DIR}/forward_${_graph}.o"
            "${MDL_BUILD_DIR}/subgraph_${_graph}.o")
        endforeach()
      endif()
    endif()

  else()
    # Determine MLIR source directory
    if(MDL_MLIR_DIR)
      # Mode B: pre-generated MLIR
      set(MLIR_SRC "${MDL_MLIR_DIR}")
    else()
      # Mode C: full pipeline (import → compile)
      if(NOT BUDDY_MLIR_ENABLE_PYTHON_PACKAGES)
        message(FATAL_ERROR
          "buddy_add_model (${MDL_NAME}): PyTorch→MLIR import needs the Buddy Python package under "
          "build/python_packages. Re-configure with:\n"
          "  -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON\n"
          "tools/buddy-codegen/build_model.py passes this by default.")
      endif()

      set(MLIR_SRC "${BIN}")

      # Stamp output: import_model may write *-w8a16.mlir etc.; a single stamp keeps
      # CMake deps correct without duplicating variant-specific filenames here.
      set(IMPORT_STAMP "${BIN}/.buddy_import_done")
      # Synced by frontend/Python → build/python_packages/buddy/compiler (target
      # python-package-buddy). import_model needs PYTHONPATH to that tree.
      # Reuse the host buddy_mlir extension; only buddy.compiler is synced into
      # this model build tree.
      set(BUDDY_PY_PKG_ROOT "${CMAKE_BINARY_DIR}/python_packages")
      if(DEFINED BUDDY_MLIR_BUILD_DIR
         AND IS_DIRECTORY "${BUDDY_MLIR_BUILD_DIR}/python_packages")
        set(BUDDY_PY_PKG_ROOT
          "${BUDDY_PY_PKG_ROOT}:${BUDDY_MLIR_BUILD_DIR}/python_packages")
      endif()
      set(IMPORT_DEPS "${GEN_CONFIG}" "${BUDDY_CODEGEN_DIR}/import_model.py")
      _buddy_local_model_deps(_local_model_deps "${MDL_LOCAL_MODEL}")
      list(APPEND IMPORT_DEPS ${_local_model_deps})
      # BUDDY_MLIR_ENABLE_PYTHON_PACKAGES is required above; target is always defined.
      if(TARGET python-package-buddy)
        list(APPEND IMPORT_DEPS python-package-buddy)
      endif()
      if(MDL_LOCAL_MODEL)
        set(_IMPORT_ENV ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${BUDDY_PY_PKG_ROOT}"
          "${MDL_LOCAL_MODEL_ENV}=${MDL_LOCAL_MODEL}")
      else()
        set(_IMPORT_ENV ${CMAKE_COMMAND} -E env "PYTHONPATH=${BUDDY_PY_PKG_ROOT}")
      endif()
      set(_IMPORT_MODEL_EXTRA_ARGS)
      if(MDL_LAYER_PARTITION)
        if(BUDDY_MODEL_LEGACY_LAYER_PARTITION)
          list(APPEND _IMPORT_MODEL_EXTRA_ARGS
            --experimental-layer-partitioned
            --skip-full-mlir
          )

          if(BUDDY_MODEL_LAYER_PARTITION_DEBUG_WRAPPERS)
            list(APPEND _IMPORT_MODEL_EXTRA_ARGS
              --layer-partition-debug-wrappers
            )
          endif()
        else()
          list(APPEND _IMPORT_MODEL_EXTRA_ARGS
            --experimental-template-partitioned
            --skip-full-mlir
          )

          if(BUDDY_MODEL_LAYER_PARTITION_DEBUG_WRAPPERS)
            message(FATAL_ERROR
              "[${MDL_NAME}] "
              "BUDDY_MODEL_LAYER_PARTITION_DEBUG_WRAPPERS is supported only by "
              "BUDDY_MODEL_LEGACY_LAYER_PARTITION=ON"
            )
          endif()
        endif()
      endif()
      if(BUDDY_MODEL_REUSE_WEIGHTS)
        list(APPEND _IMPORT_MODEL_EXTRA_ARGS --reuse-existing-weights)
      endif()
      set(_IMPORT_PAYLOAD_FILES)
      foreach(_payload IN LISTS MDL_IMPORT_PAYLOADS)
        list(APPEND _IMPORT_PAYLOAD_FILES "${BIN}/${_payload}")
        list(APPEND MDL_EXTRA_STAGE4_DEPS "${BIN}/${_payload}")
      endforeach()
      if(MDL_MTP)
        list(APPEND _IMPORT_PAYLOAD_FILES
          "${BIN}/mtp-w4g32-f32.data" "${BIN}/mtp-w4g32-q4.data")
      endif()
      add_custom_command(
        OUTPUT "${IMPORT_STAMP}"
        BYPRODUCTS ${_IMPORT_PAYLOAD_FILES}
        COMMAND ${_IMPORT_ENV}
                "${Python3_EXECUTABLE}" "${BUDDY_CODEGEN_DIR}/import_model.py"
                --config "${GEN_CONFIG}" --output-dir "${BIN}"
                ${_IMPORT_MODEL_EXTRA_ARGS}
        COMMAND "${CMAKE_COMMAND}" -E touch "${IMPORT_STAMP}"
        DEPENDS ${IMPORT_DEPS} ${MDL_IMPORT_DEPS}
        COMMENT "[${MDL_NAME}] Stage 1: importing model → MLIR + weights"
        VERBATIM
      )
      set(MLIR_COMPILE_DEPS "${IMPORT_STAMP}")
    endif()

    if(MDL_MLIR_DIR)
      if(MDL_LAYER_PARTITION)
        set(MLIR_COMPILE_DEPS
          "${MLIR_SRC}/layer_partitioned/partition_manifest.json"
          "${MLIR_SRC}/layer_partitioned/forward_prefill.mlir"
          "${MLIR_SRC}/layer_partitioned/forward_decode.mlir")
      elseif(MDL_TIERED_KV_CACHE)
        set(MLIR_COMPILE_DEPS)
        foreach(CACHE_SIZE ${MDL_TIERED_CACHE_SIZES})
          list(APPEND MLIR_COMPILE_DEPS
            "${MLIR_SRC}/forward_prefill_${CACHE_SIZE}.mlir"
            "${MLIR_SRC}/subgraph0_prefill_${CACHE_SIZE}.mlir"
            "${MLIR_SRC}/forward_decode_${CACHE_SIZE}.mlir"
            "${MLIR_SRC}/subgraph0_decode_${CACHE_SIZE}.mlir")
        endforeach()
      else()
        set(MLIR_COMPILE_DEPS
          "${MLIR_SRC}/forward_prefill.mlir"
          "${MLIR_SRC}/subgraph0_prefill.mlir"
          "${MLIR_SRC}/forward_decode.mlir"
          "${MLIR_SRC}/subgraph0_decode.mlir"
        )
        if(MDL_VERIFY_ROWS)
          list(APPEND MLIR_COMPILE_DEPS
            "${MLIR_SRC}/forward_verify-w4g32.mlir"
            "${MLIR_SRC}/subgraph0_verify-w4g32.mlir")
        endif()
        if(MDL_MTP)
          foreach(_graph IN LISTS _mtp_graphs)
            list(APPEND MLIR_COMPILE_DEPS
              "${MLIR_SRC}/forward_${_graph}-w4g32.mlir"
              "${MLIR_SRC}/subgraph0_${_graph}-w4g32.mlir")
          endforeach()
        endif()
      endif()
    endif()

    set(MDL_OPENMP_RUNTIME_ARGS)
    if(BUDDY_OPENMP_RUNTIME_LIBRARY)
      set(MDL_OPENMP_RUNTIME_ARGS
        --openmp-runtime-lib "${BUDDY_OPENMP_RUNTIME_LIBRARY}")
    endif()

    if(MDL_LAYER_PARTITION)
      # ── Stage 2/3: partitioned MLIR → .o → .so via compile_pipeline.py ───
      set(PARTITIONED_MLIR_SRC "${MLIR_SRC}/layer_partitioned")
      set(PARTITIONED_OBJ_DIR "${BIN}/obj_partitioned")
      add_custom_command(
        OUTPUT "${MODEL_SO}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${PARTITIONED_OBJ_DIR}"
        COMMAND "${Python3_EXECUTABLE}" "${BUDDY_CODEGEN_DIR}/compile_pipeline.py"
                --config "${GEN_CONFIG}"
                --compile-partitioned
                --link
                --mlir-dir "${PARTITIONED_MLIR_SRC}"
                --output-dir "${PARTITIONED_OBJ_DIR}"
                --output-so "${MODEL_SO}"
                --buddy-opt "${BUDDY_BINARY_DIR}/buddy-opt"
                --llvm-tools-dir "${LLVM_TOOLS_BINARY_DIR}"
                "--llc-attrs=${MDL_LLC_ATTRS}"
                --cxx "${CMAKE_CXX_COMPILER}"
                --llvm-lib-dir "${LLVM_LIBRARY_DIR}"
                ${MDL_OPENMP_RUNTIME_ARGS}
                ${MDL_RVV_VLEN_LINK_ARGS}
                -j "${MDL_COMPILE_JOBS}"
        DEPENDS
          buddy-opt
          "${GEN_CONFIG}"
          "${BUDDY_CODEGEN_DIR}/compile_pipeline.py"
          ${MLIR_COMPILE_DEPS}
          ${MDL_RVV_VLEN_OBJ}
        COMMENT "[${MDL_NAME}] Stage 2/3: partitioned MLIR → ${MDL_NAME}_model.so"
        VERBATIM
      )
    else()
      # ── Stage 2: MLIR → .o via compile_pipeline.py ───────────────────────
      # "prefill_ime": the IME kernels go through buddy-translate.
      set(_mdl_tools buddy-opt)
      if(MDL_PREFILL_IME OR MDL_MTP)
        list(APPEND _mdl_tools buddy-translate)
      endif()
      add_custom_command(
        OUTPUT ${OBJ_FILES}
        COMMAND "${Python3_EXECUTABLE}" "${BUDDY_CODEGEN_DIR}/compile_pipeline.py"
                --config "${GEN_CONFIG}"
                --compile-all
                --mlir-dir "${MLIR_SRC}"
                --output-dir "${BIN}"
                --buddy-opt "${BUDDY_BINARY_DIR}/buddy-opt"
                --llvm-tools-dir "${LLVM_TOOLS_BINARY_DIR}"
                "--llc-attrs=${MDL_LLC_ATTRS}"
                -j "${MDL_COMPILE_JOBS}"
        DEPENDS
          ${_mdl_tools}
          "${GEN_CONFIG}"
          "${BUDDY_CODEGEN_DIR}/compile_pipeline.py"
          ${MLIR_COMPILE_DEPS}
        COMMENT "[${MDL_NAME}] Stage 2: MLIR → .o (compile_pipeline.py)"
        VERBATIM
      )
    endif()
  endif()

  # ── Stage 3: link .o → .so ─────────────────────────────────────────────
  set(MDL_STAGE3_LINKER "${CMAKE_CXX_COMPILER}")
  set(MDL_STAGE3_LINK_OPTS)
  set(MDL_STAGE3_LIBS -lomp -lmlir_c_runner_utils -lm)
  set(MDL_STAGE3_LINK_DIRS "${LLVM_LIBRARY_DIR}")
  set(MDL_STAGE3_RPATH_DIRS "${LLVM_LIBRARY_DIR}")

  if(BUDDY_OPENMP_RUNTIME_LIBRARY AND EXISTS "${BUDDY_OPENMP_RUNTIME_LIBRARY}")
    get_filename_component(_BUDDY_OPENMP_RUNTIME_DIR
      "${BUDDY_OPENMP_RUNTIME_LIBRARY}" DIRECTORY)
    set(MDL_STAGE3_LIBS
      "${BUDDY_OPENMP_RUNTIME_LIBRARY}"
      -lmlir_c_runner_utils
      -lm)
    list(APPEND MDL_STAGE3_LINK_DIRS "${_BUDDY_OPENMP_RUNTIME_DIR}")
    list(APPEND MDL_STAGE3_RPATH_DIRS "${_BUDDY_OPENMP_RUNTIME_DIR}")
  else()
    get_filename_component(_BUDDY_LLVM_BUILD_DIR "${LLVM_LIBRARY_DIR}" DIRECTORY)
    set(_BUDDY_OPENMP_RUNTIME_DIR
      "${_BUDDY_LLVM_BUILD_DIR}/runtimes/runtimes-bins/openmp/runtime/src")
    if(EXISTS "${_BUDDY_OPENMP_RUNTIME_DIR}/libomp${CMAKE_SHARED_LIBRARY_SUFFIX}")
      list(APPEND MDL_STAGE3_LINK_DIRS "${_BUDDY_OPENMP_RUNTIME_DIR}")
      list(APPEND MDL_STAGE3_RPATH_DIRS "${_BUDDY_OPENMP_RUNTIME_DIR}")
    endif()
  endif()

  if(IS_RVV_CROSSCOMPILE)
    set(CMAKE_C_COMPILER "${BUDDY_MLIR_BUILD_DIR}/../llvm/build/bin/clang")
    set(CMAKE_CXX_COMPILER
        "${BUDDY_MLIR_BUILD_DIR}/../llvm/build/bin/clang++")
    set(MDL_STAGE3_LINKER "${CMAKE_CXX_COMPILER}")

    set(RISCV_LINK_OPTS
      --target=riscv64-unknown-linux-gnu
      "--sysroot=${RISCV_GNU_TOOLCHAIN}/sysroot"
      "--gcc-toolchain=${RISCV_GNU_TOOLCHAIN}")
    set(MDL_STAGE3_LINK_OPTS
      ${RISCV_LINK_OPTS}
      "-Wl,-rpath,\$ORIGIN")
    set(MDL_STAGE3_LIBS
      "${RISCV_OMP_SHARED}"
      "${RISCV_MLIR_C_RUNNER_UTILS}"
      -lm)
  elseif(NOT APPLE)
    # Native builds resolve the embedded runtime deps relative to the model.
    list(APPEND MDL_STAGE3_LINK_OPTS "-Wl,-rpath,\$ORIGIN")
  endif()

  # Runtime support compiled into the model library (spec fields above).
  set(_mdl_runtime_srcs)
  if(MDL_ARENA)
    list(APPEND _mdl_runtime_srcs "${BUDDY_SOURCE_DIR}/runtime/arena/BuddyArena.c")
  endif()
  if(MDL_PREFILL_IME OR MDL_IME OR MDL_MTP)
    # The IME prefill tiles read their activations from the A100 TCM, the
    # IME convolutions of "ime" (models/yolov8) weights.
    list(APPEND _mdl_runtime_srcs
      "${BUDDY_SOURCE_DIR}/runtime/spacemit/BuddySpacemitTcm.c")
  endif()
  if(MDL_THREAD_POOL)
    list(APPEND _mdl_runtime_srcs
      "${BUDDY_SOURCE_DIR}/runtime/threadpool/BuddyThreadPool.c")
    # The pool implements the OpenMP entry points the model calls.
    list(REMOVE_ITEM MDL_STAGE3_LIBS
      -lomp "${BUDDY_OPENMP_RUNTIME_LIBRARY}" "${RISCV_OMP_SHARED}")
    # dladdr (the names in its profile) is in libdl before glibc 2.34
    list(APPEND MDL_STAGE3_LIBS -lpthread -ldl)
  endif()
  set(MDL_STAGE3_EXTRA_OBJS)
  foreach(_src ${_mdl_runtime_srcs})
    get_filename_component(_name "${_src}" NAME_WE)
    set(_obj "${BIN}/${_name}.o")
    set(_opts)
    if(IS_RVV_CROSSCOMPILE)
      set(_opts ${RISCV_LINK_OPTS})
    endif()
    # "arena_prefault_mb": the arena's pages faulted in at load
    if(_name STREQUAL "BuddyArena" AND MDL_ARENA_PREFAULT_MB GREATER 0)
      list(APPEND _opts
        "-DBUDDY_ARENA_DEFAULT_PREFAULT_MB=${MDL_ARENA_PREFAULT_MB}")
    endif()
    add_custom_command(
      OUTPUT "${_obj}"
      COMMAND "${CMAKE_C_COMPILER}" ${_opts} -O2 -fPIC -c "${_src}" -o "${_obj}"
      DEPENDS "${_src}" "${MDL_SPEC}"
      COMMENT "[${MDL_NAME}] Compiling ${_name}.c into the model library"
      VERBATIM
    )
    list(APPEND MDL_STAGE3_EXTRA_OBJS "${_obj}")
  endforeach()
  # the VLEN check (above)
  list(APPEND MDL_STAGE3_EXTRA_OBJS ${MDL_RVV_VLEN_OBJ})

  if(APPLE)
    set(_BUDDY_MODEL_LINK_FLAGS
      "-Wl,-install_name,@rpath/${MODEL_SO_BASENAME}"
    )
  else()
    set(_BUDDY_MODEL_LINK_FLAGS
      "-Wl,-soname,${MODEL_SO_BASENAME}"
      "-Wl,--allow-multiple-definition"
    )
  endif()

  set(MDL_STAGE3_LINK_DIR_ARGS)
  foreach(_link_dir ${MDL_STAGE3_LINK_DIRS})
    list(APPEND MDL_STAGE3_LINK_DIR_ARGS "-L${_link_dir}")
  endforeach()
  set(MDL_STAGE3_RPATH_ARGS)
  foreach(_rpath_dir ${MDL_STAGE3_RPATH_DIRS})
    list(APPEND MDL_STAGE3_RPATH_ARGS "-Wl,-rpath,${_rpath_dir}")
  endforeach()

  if(NOT MDL_LAYER_PARTITION OR
     MDL_MODEL_KIND STREQUAL "single_forward")
    add_custom_command(
      OUTPUT "${MODEL_SO}"
      COMMAND ${MDL_STAGE3_LINKER}
                ${MDL_STAGE3_LINK_OPTS}
                -shared -fPIC
                ${_BUDDY_MODEL_LINK_FLAGS}
                -o "${MODEL_SO}"
                ${OBJ_FILES}
                ${MDL_STAGE3_EXTRA_OBJS}
                ${MDL_STAGE3_LINK_DIR_ARGS}
                ${MDL_STAGE3_RPATH_ARGS}
                ${MDL_STAGE3_LIBS}
      DEPENDS ${OBJ_FILES} ${MDL_STAGE3_EXTRA_OBJS}
      COMMENT "[${MDL_NAME}] Stage 3: linking ${MDL_NAME}_model.so"
      VERBATIM
    )
  endif()

  add_custom_target(${MDL_NAME}_model_so
    DEPENDS "${MODEL_SO}"
    COMMENT "${MODEL_SO_BASENAME} -> ${MODEL_SO}"
  )

  # ════════════════════════════════════════════════════════════════════════════
  # Part 3: rax-pack → .rax
  # ════════════════════════════════════════════════════════════════════════════

  if(MDL_ASSET_FILES)
    set(MDL_ASSET_DSTS)
    foreach(_asset_src ${MDL_ASSET_FILES})
      get_filename_component(_asset_name "${_asset_src}" NAME)
      set(_asset_dst "${BIN}/${_asset_name}")
      if(_asset_src STREQUAL _asset_dst)
        # written into the model's directory by the import (IMPORT_PAYLOADS)
        list(APPEND MDL_ASSET_DSTS "${_asset_dst}" "${IMPORT_STAMP}")
        continue()
      endif()
      add_custom_command(
        OUTPUT "${_asset_dst}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_asset_src}" "${_asset_dst}"
        DEPENDS "${_asset_src}"
        COMMENT "[${MDL_NAME}] Copying ${_asset_name}"
        VERBATIM
      )
      list(APPEND MDL_ASSET_DSTS "${_asset_dst}")
    endforeach()
  else()
    # Copy vocab.txt alongside the .rax (and make it visible to rax-pack payload
    # embedding via file:vocab.txt URI).
    set(VOCAB_SRC "${CMAKE_SOURCE_DIR}/examples/BuddyDeepSeekR1/vocab.txt")
    set(VOCAB_DST "${BIN}/vocab.txt")

    add_custom_command(
      OUTPUT  "${VOCAB_DST}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${VOCAB_SRC}" "${VOCAB_DST}"
      DEPENDS "${VOCAB_SRC}"
      COMMENT "[${MDL_NAME}] Copying vocab.txt"
      VERBATIM
    )
    set(MDL_ASSET_DSTS "${VOCAB_DST}")
  endif()

  set(MODEL_RAX "${BIN}/${MDL_NAME}.rax")
  set(RAX_PACK_ARGS)
  if(BUDDY_RAX_EMBED_PAYLOAD)
    list(APPEND RAX_PACK_ARGS --embed-payload)
  endif()

  set(MDL_STAGE4_DEPS
    rax-pack
    "${GEN_RHAL}"
    "${MODEL_SO}"
    ${MDL_ASSET_DSTS})
  if(NOT _rvv_runtime_only)
    list(APPEND MDL_STAGE4_DEPS ${RUNNER_PLUGIN_TARGET} ${MODEL_PLUGIN_TARGET})
  endif()
  if(MDL_MODEL_KIND STREQUAL "single_forward")
    list(APPEND MDL_STAGE4_DEPS "${BIN}/arg0.data")
  endif()
  list(APPEND MDL_STAGE4_DEPS ${MDL_EXTRA_STAGE4_DEPS})

  add_custom_command(
    OUTPUT "${MODEL_RAX}"
    COMMAND "${CMAKE_BINARY_DIR}/bin/rax-pack"
            "${GEN_RHAL}" -o "${MODEL_RAX}" ${RAX_PACK_ARGS}
    DEPENDS ${MDL_STAGE4_DEPS}
    COMMENT "[${MDL_NAME}] Stage 4: packing ${MDL_NAME}.rax"
    VERBATIM
  )

  add_custom_target(${MDL_NAME}_rax
    DEPENDS "${MODEL_RAX}" ${MDL_ASSET_DSTS}
    COMMENT "${MDL_NAME}.rax -> ${BIN}"
  )

endfunction()
