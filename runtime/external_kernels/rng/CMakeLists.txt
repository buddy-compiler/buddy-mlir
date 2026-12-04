# -----------------------------------------------------------------------------
# RNG helpers for external-call based lowering paths.
# -----------------------------------------------------------------------------

add_library(buddy_external_rng SHARED RNGUtils.cpp)
target_compile_features(buddy_external_rng PRIVATE cxx_std_17)
install(TARGETS buddy_external_rng
        EXPORT BuddyMLIRTargets
        COMPONENT buddy_runtime)

# Match the generator ABI of the interpreter used by the frontend.
if(BUDDY_MLIR_ENABLE_PYTHON_PACKAGES AND Python3_EXECUTABLE)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE buddy_torch_prefix OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE buddy_torch_result ERROR_QUIET)
  if(buddy_torch_result EQUAL 0)
    find_package(Torch QUIET PATHS "${buddy_torch_prefix}" NO_DEFAULT_PATH)
    if(Torch_FOUND)
      add_library(buddy_torch_normal SHARED TorchNormal.cpp)
      target_compile_features(buddy_torch_normal PRIVATE cxx_std_20)
      target_link_libraries(buddy_torch_normal PRIVATE ${TORCH_LIBRARIES})
      install(TARGETS buddy_torch_normal EXPORT BuddyMLIRTargets COMPONENT buddy_runtime)
    endif()
  endif()
endif()
