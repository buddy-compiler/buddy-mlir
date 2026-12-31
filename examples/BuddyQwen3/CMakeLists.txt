# Detect RISC-V Vector (RVV) platform
# Use HAVE_LOCAL_RVV from check_simd.cmake which is already called in the main CMakeLists.txt
if(HAVE_LOCAL_RVV)
  set(IS_RVV_PLATFORM ON)
  message(STATUS "RISC-V Vector (RVV) platform detected")
endif()

# Set platform-specific variables
if(IS_RVV_PLATFORM)
  set(OPENMP_NUM_THREADS "num-threads=32")
  set(LLC_RISCV_ATTRS "-mattr=+m,+d,+v")
  set(RISCV_COMPILE_OPTS "-march=rv64gcv;-mabi=lp64d;-O3;-Wall")
  set(RISCV_LINK_OPTS "-march=rv64gcv;-mabi=lp64d")
else()
  set(OPENMP_NUM_THREADS "num-threads=48")
  set(LLC_RISCV_ATTRS "-mcpu=native")
endif()

set(QWEN3_LAYER_PARTITIONED_DIR ${CMAKE_CURRENT_BINARY_DIR}/layer_partitioned)
# Template partitioning of Qwen3-0.6B produces one template each for the
# embedding prelude, the repeated decoder layer, and the output epilogue.
set(QWEN3_TEMPLATE_IDS 0 1 2)

function(qwen3_add_forward_object output input)
  add_custom_command(
    OUTPUT ${output}
    COMMAND ${BUDDY_BINARY_DIR}/buddy-opt ${input}
              -expand-strided-metadata
              -canonicalize
              -cse
              -memref-expand
              -arith-expand
              -convert-vector-to-llvm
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
          ${LLVM_TOOLS_BINARY_DIR}/llc ${LLC_RISCV_ATTRS} -filetype=obj -relocation-model=pic -O3
            -o ${output}
    DEPENDS ${input} buddy-opt ${LLVM_TOOLS_BINARY_DIR}/mlir-translate
            ${LLVM_TOOLS_BINARY_DIR}/llvm-as ${LLVM_TOOLS_BINARY_DIR}/llc
    COMMENT "Building ${output}"
    VERBATIM
  )
endfunction()

function(qwen3_add_prefill_object output input)
  add_custom_command(
    OUTPUT ${output}
    COMMAND ${BUDDY_BINARY_DIR}/buddy-opt ${input}
              -simplify-tosa-reshape |
            ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
              -pass-pipeline "builtin.module(func.func(tosa-to-linalg-named),func.func(tosa-to-linalg),func.func(tosa-to-tensor),func.func(tosa-to-arith))" |
            ${BUDDY_BINARY_DIR}/buddy-opt
              -eliminate-empty-tensors
              -empty-tensor-to-alloc-tensor
              -convert-elementwise-to-linalg
              -one-shot-bufferize=bufferize-function-boundaries
              -expand-strided-metadata
              -ownership-based-buffer-deallocation
              -canonicalize
              -buffer-deallocation-simplification
              -bufferization-lower-deallocations
              -cse
              -canonicalize
              -optimize-allocation-liveness
              -matmul-vectorization-blis
              -batchmatmul-optimize
              -batchmatmul-transpose-b-vectorization
              -convert-linalg-to-affine-loops
              -affine-parallelize
              -convert-vector-to-scf
              -lower-affine
              -convert-scf-to-openmp=num-threads=48
              -cse
              -memref-expand
              -arith-expand
              -convert-vector-to-llvm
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
          ${LLVM_TOOLS_BINARY_DIR}/llc ${LLC_RISCV_ATTRS} -filetype=obj -relocation-model=pic -O3
            -o ${output}
    DEPENDS ${input} buddy-opt ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
            ${LLVM_TOOLS_BINARY_DIR}/mlir-translate ${LLVM_TOOLS_BINARY_DIR}/llvm-as
            ${LLVM_TOOLS_BINARY_DIR}/llc
    COMMENT "Building ${output}"
    VERBATIM
  )
endfunction()

function(qwen3_add_decode_object output input)
  add_custom_command(
    OUTPUT ${output}
    COMMAND ${BUDDY_BINARY_DIR}/buddy-opt ${input}
              -simplify-tosa-reshape
              -simplify-tosa-matmul-scalar |
            ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
              -pass-pipeline "builtin.module(func.func(tosa-to-linalg-named),func.func(tosa-to-linalg),func.func(tosa-to-tensor),func.func(tosa-to-arith))" |
            ${BUDDY_BINARY_DIR}/buddy-opt
              -eliminate-empty-tensors
              -empty-tensor-to-alloc-tensor
              -convert-elementwise-to-linalg
              -one-shot-bufferize=bufferize-function-boundaries
              -expand-strided-metadata
              -ownership-based-buffer-deallocation
              -canonicalize
              -buffer-deallocation-simplification
              -bufferization-lower-deallocations
              -cse
              -canonicalize
              -optimize-allocation-liveness
              -eliminate-memref-copy
              -assume-tight-memref-layout
              -staticize-memref-layout
              -matmul-vectorization-decode=vector-size=128
              -batch-matmul-vectorization-decode=vector-size=128
              -batchmatmul-transpose-b-vectorization=vector-size=16
              -convert-linalg-to-affine-loops
              -convert-vector-to-scf
              -lower-affine
              -convert-scf-to-openmp=${OPENMP_NUM_THREADS}
              -cse
              -memref-expand
              -arith-expand
              -convert-vector-to-llvm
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
          ${LLVM_TOOLS_BINARY_DIR}/llc ${LLC_RISCV_ATTRS} -filetype=obj -relocation-model=pic -O3
            -o ${output}
    DEPENDS ${input} buddy-opt ${LLVM_TOOLS_BINARY_DIR}/mlir-opt
            ${LLVM_TOOLS_BINARY_DIR}/mlir-translate ${LLVM_TOOLS_BINARY_DIR}/llvm-as
            ${LLVM_TOOLS_BINARY_DIR}/llc
    COMMENT "Building ${output}"
    VERBATIM
  )
endfunction()

set(QWEN3_IMPORT_OUTPUTS
  ${QWEN3_LAYER_PARTITIONED_DIR}/forward_prefill.mlir
  ${QWEN3_LAYER_PARTITIONED_DIR}/forward_decode.mlir
  ${CMAKE_CURRENT_BINARY_DIR}/arg0_0_6b.data
)
foreach(kind prefill decode)
  foreach(id ${QWEN3_TEMPLATE_IDS})
    list(APPEND QWEN3_IMPORT_OUTPUTS
      ${QWEN3_LAYER_PARTITIONED_DIR}/subgraph0_${kind}${id}.mlir)
  endforeach()
endforeach()

add_custom_command(
  OUTPUT ${QWEN3_IMPORT_OUTPUTS}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/import_qwen3.py
          --output-dir ${CMAKE_CURRENT_BINARY_DIR}
          --precision f32
  DEPENDS ${BUDDY_PYTHON_IMPORT_DEPENDS}
          ${CMAKE_CURRENT_SOURCE_DIR}/import_qwen3.py
  COMMENT "Generating partitioned Qwen3 MLIR and arg0.data..."
)

set(QWEN3_OBJECTS)
foreach(kind prefill decode)
  qwen3_add_forward_object(
    ${QWEN3_LAYER_PARTITIONED_DIR}/forward_${kind}.o
    ${QWEN3_LAYER_PARTITIONED_DIR}/forward_${kind}.mlir
  )
  list(APPEND QWEN3_OBJECTS
    ${QWEN3_LAYER_PARTITIONED_DIR}/forward_${kind}.o)
  foreach(id ${QWEN3_TEMPLATE_IDS})
    set(input ${QWEN3_LAYER_PARTITIONED_DIR}/subgraph0_${kind}${id}.mlir)
    set(output ${QWEN3_LAYER_PARTITIONED_DIR}/subgraph0_${kind}${id}.o)
    if("${kind}" STREQUAL "prefill")
      qwen3_add_prefill_object(${output} ${input})
    else()
      qwen3_add_decode_object(${output} ${input})
    endif()
    list(APPEND QWEN3_OBJECTS ${output})
  endforeach()
endforeach()

add_library(QWEN3_0_6B STATIC ${QWEN3_OBJECTS})
set_target_properties(
  QWEN3_0_6B
  PROPERTIES
  LINKER_LANGUAGE C)

add_executable(buddy-qwen3-0.6b-run buddy-qwen3-0.6b-main.cpp)

set(QWEN3_0_6B_EXAMPLE_PATH ${CMAKE_CURRENT_SOURCE_DIR})
set(QWEN3_0_6B_EXAMPLE_BUILD_PATH ${CMAKE_CURRENT_BINARY_DIR})

target_compile_definitions(buddy-qwen3-0.6b-run PRIVATE
  QWEN3_0_6B_EXAMPLE_PATH="${QWEN3_0_6B_EXAMPLE_PATH}/"
  QWEN3_0_6B_EXAMPLE_BUILD_PATH="${QWEN3_0_6B_EXAMPLE_BUILD_PATH}/"
)


target_link_directories(buddy-qwen3-0.6b-run PRIVATE ${LLVM_LIBRARY_DIR})

set(BUDDY_QWEN3_0_6B_LIBS
  QWEN3_0_6B
  mlir_c_runner_utils
  omp
)

if(BUDDY_MLIR_USE_MIMALLOC)
  list(APPEND BUDDY_QWEN3_0_6B_LIBS mimalloc)
endif()

target_link_libraries(buddy-qwen3-0.6b-run ${BUDDY_QWEN3_0_6B_LIBS} CLI11)

add_test(
  NAME example.buddy-qwen3-0.6b-run
  COMMAND sh -c "printf '%s\n' 'Hi' | \"$<TARGET_FILE:buddy-qwen3-0.6b-run>\" --max-tokens 128"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)
set_tests_properties(
  example.buddy-qwen3-0.6b-run
  PROPERTIES
    LABELS "example"
    PASS_REGULAR_EXPRESSION "Hello! How can I assist you today?"
    TIMEOUT 3600
)
