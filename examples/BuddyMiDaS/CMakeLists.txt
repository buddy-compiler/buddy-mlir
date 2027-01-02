set(BUDDY_MIDAS_DIR "" CACHE PATH "Local MiDaS and EfficientNet sources and checkpoint")
set(BUDDY_MIDAS_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "Python with MiDaS dependencies")
set(BUDDY_MIDAS_RISCV_CXX "" CACHE FILEPATH "Optional RISC-V Linux cross compiler")

if(NOT TARGET BuddyMLIRPythonModules)
  message(FATAL_ERROR "MiDaS requires BUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON")
endif()

set(midas_weights "${BUDDY_MIDAS_DIR}/midas_v21_small_256.pt")
if(NOT EXISTS "${midas_weights}"
   OR NOT EXISTS "${BUDDY_MIDAS_DIR}/MiDaS/midas/midas_net_custom.py"
   OR NOT EXISTS "${BUDDY_MIDAS_DIR}/gen-efficientnet-pytorch/hubconf.py")
  message(FATAL_ERROR "Set BUDDY_MIDAS_DIR as described in examples/BuddyMiDaS/README.md")
endif()

set(src "${CMAKE_CURRENT_SOURCE_DIR}")
set(out "${CMAKE_CURRENT_BINARY_DIR}")
set(python ${CMAKE_COMMAND} -E env
    "PYTHONPATH=${BUDDY_MLIR_PYTHON_PACKAGES_DIR}:$ENV{PYTHONPATH}"
    "${BUDDY_MIDAS_PYTHON}" -B)

# The package target only orders the import after synchronization. Track the
# synchronized files and both external Python packages for incremental builds.
get_directory_property(frontend_files DIRECTORY "${BUDDY_SOURCE_DIR}/frontend/Python"
                       DEFINITION PYTHON_OUTPUT_FILES)
file(GLOB_RECURSE model_files CONFIGURE_DEPENDS
     "${BUDDY_MIDAS_DIR}/MiDaS/midas/*.py"
     "${BUDDY_MIDAS_DIR}/gen-efficientnet-pytorch/geffnet/*.py")
add_custom_command(
  OUTPUT forward.mlir subgraph0.mlir params.bin manifest.json midas-config.h
  COMMAND ${python} "${src}/import_midas.py" --model-dir "${BUDDY_MIDAS_DIR}"
          --output-dir "${out}"
  DEPENDS ${BUDDY_PYTHON_IMPORT_DEPENDS} python-package-buddy ${frontend_files}
          "${src}/import_midas.py" "${src}/midas_model.py"
          "${midas_weights}" ${model_files}
          "${BUDDY_MIDAS_DIR}/gen-efficientnet-pytorch/hubconf.py"
  VERBATIM)

# Convert strided copies before lowering so the target needs no MLIR runtime.
configure_file(schedule.mlir schedule.mlir COPYONLY)
string(CONCAT graph_pipeline
  "builtin.module(transform-preload-library{transform-library-paths=schedule.mlir},"
  "func.func(tosa-to-linalg-named{prefer-conv2d-kernel-layout-hwcf},"
  "tosa-to-arith,tosa-to-linalg,tosa-to-tensor),convert-elementwise-to-linalg,"
  "canonicalize,cse,transform-interpreter{entry-point=layouts},"
  "linalg-fuse-elementwise-ops,canonicalize,cse,"
  "one-shot-bufferize{bufferize-function-boundaries},buffer-deallocation-pipeline,"
  "canonicalize,cse,func.func(optimize-allocation-liveness,convert-strided-memref-copy-to-linalg),"
  "transform-interpreter{entry-point=convolutions},canonicalize,cse,"
  "convert-linalg-to-loops,lower-affine,canonicalize,cse,"
  "transform-interpreter{entry-point=contract},math-uplift-to-fma,"
  "convert-scf-to-cf,convert-cf-to-llvm,expand-strided-metadata,lower-affine,"
  "func.func(llvm-request-c-wrappers),convert-arith-to-llvm,convert-math-to-llvm,"
  "convert-math-to-libm,convert-func-to-llvm,finalize-memref-to-llvm,"
  "reconcile-unrealized-casts)")

add_custom_command(
  OUTPUT forward.ll subgraph0.ll
  BYPRODUCTS forward.llvm.mlir subgraph0.llvm.mlir
  COMMAND buddy-opt forward.mlir -llvm-request-c-wrappers -expand-strided-metadata
          -lower-affine -convert-arith-to-llvm -finalize-memref-to-llvm
          -convert-func-to-llvm -reconcile-unrealized-casts -o forward.llvm.mlir
  COMMAND buddy-opt subgraph0.mlir "-pass-pipeline=${graph_pipeline}" -o subgraph0.llvm.mlir
  COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir forward.llvm.mlir -o forward.ll
  COMMAND ${LLVM_TOOLS_BINARY_DIR}/mlir-translate -mlir-to-llvmir subgraph0.llvm.mlir -o subgraph0.ll
  DEPENDS buddy-opt forward.mlir subgraph0.mlir "${out}/schedule.mlir"
  VERBATIM)

function(midas_objects arch)
  foreach(unit forward subgraph0)
    add_custom_command(
      OUTPUT ${unit}.${arch}.o
      BYPRODUCTS ${unit}.${arch}.bc
      COMMAND ${LLVM_TOOLS_BINARY_DIR}/opt "-passes=default<O3>" ${ARGN}
              ${unit}.ll -o ${unit}.${arch}.bc
      COMMAND ${LLVM_TOOLS_BINARY_DIR}/llc -O3 -filetype=obj -relocation-model=pic
              ${ARGN} ${unit}.${arch}.bc -o ${unit}.${arch}.o
      DEPENDS ${unit}.ll
      VERBATIM)
  endforeach()
endfunction()

midas_objects(host -mcpu=native)
add_executable(buddy-midas-run buddy-midas-main.cpp midas-config.h forward.host.o subgraph0.host.o)
target_include_directories(buddy-midas-run PRIVATE "${out}")

add_test(NAME example.buddy-midas-run
  COMMAND ${python} "${src}/verify.py" --model-dir "${BUDDY_MIDAS_DIR}"
          --artifacts "${out}" --runner $<TARGET_FILE:buddy-midas-run>)
set_tests_properties(example.buddy-midas-run PROPERTIES LABELS "example" TIMEOUT 300)

if(BUDDY_MIDAS_RISCV_CXX)
  include("${BUDDY_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_rvv_vlen.cmake")
  buddy_rvv_vlen_llc_attrs(rvv_attrs LLC_ATTRS "-mattr=+m,+a,+f,+d,+c,+v"
    VLEN "${BUDDY_RISCV_VLEN}" CONTEXT MiDaS)
  separate_arguments(rvv_attrs NATIVE_COMMAND "${rvv_attrs}")
  if(BUDDY_RISCV_VLEN)
    set(vlen_check "${BUDDY_SOURCE_DIR}/runtime/rvv/BuddyRvvVlen.c")
    set(vlen_flags "-DBUDDY_RVV_VLEN=${BUDDY_RISCV_VLEN}" "${vlen_check}")
  endif()
  # Keep the output-channel loop available for RVV vectorization.
  midas_objects(rv64 -mtriple=riscv64-unknown-linux-gnu ${rvv_attrs}
    -target-abi=lp64d -unroll-max-count=4 -unroll-full-max-count=4)
  set(includes ${MLIR_INCLUDE_DIRS})
  list(TRANSFORM includes PREPEND "-I")
  add_custom_command(
    OUTPUT buddy-midas-run-rv64
    COMMAND "${BUDDY_MIDAS_RISCV_CXX}" -std=c++17 -O3 -static -march=rv64gcv -mabi=lp64d
            ${includes} "-I${out}" "${src}/buddy-midas-main.cpp" ${vlen_flags}
            forward.rv64.o subgraph0.rv64.o -o buddy-midas-run-rv64
    DEPENDS "${src}/buddy-midas-main.cpp" ${vlen_check}
            midas-config.h forward.rv64.o subgraph0.rv64.o
    VERBATIM)
  add_custom_target(buddy-midas-rv64 DEPENDS "${out}/buddy-midas-run-rv64")
endif()
