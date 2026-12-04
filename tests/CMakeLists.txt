add_subdirectory(Interface)
add_subdirectory(Runtime)

add_llvm_executable(buddy-kernel-contract-policy-test
  KernelContract/source-policy.cpp)
target_link_libraries(buddy-kernel-contract-policy-test PRIVATE
  BuddyKernelContract MLIRParser MLIRFuncDialect MLIRMemRefDialect)

set(BUDDY_TEST_HAS_LAPACK 0)
if(TARGET buddy_external_lapack)
  set(BUDDY_TEST_HAS_LAPACK 1)
endif()

set(BUDDY_TEST_HAS_TORCH_NORMAL 0)
if(TARGET buddy_torch_normal)
  set(BUDDY_TEST_HAS_TORCH_NORMAL 1)
endif()

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(BUDDY_TEST_DEPENDS
  FileCheck count not
  buddy-opt
  buddy-kernel-contract-policy-test
  buddy-translate
  buddy-llc
  buddy-container-test
  buddy-audio-container-test
  buddy-text-container-test
  buddy-rax-dependencies-test
  buddy-sampler-test
  buddy-perplexity-test
  buddy-text-generation-test
  buddy-legacy-generation-test
  buddy-deepseek-resident-model-test
  buddy-serving-generation-test
  mlir-runner
  )

if(BUDDY_ENABLE_OPENCV)
  list(APPEND BUDDY_TEST_DEPENDS buddy-image-container-test)
endif()

if(BUDDY_MLIR_ENABLE_DIP_LIB)
  list(APPEND BUDDY_TEST_DEPENDS buddy-new-image-container-test-bmp)
  if(BUDDY_ENABLE_PNG)
    list(APPEND BUDDY_TEST_DEPENDS buddy-new-image-container-test-png)
  endif()
endif()

if(BUDDY_TEST_HAS_LAPACK)
  list(APPEND BUDDY_TEST_DEPENDS buddy_external_lapack)
endif()

if(MLIR_ENABLE_BINDINGS_PYTHON)
  list(APPEND BUDDY_TEST_DEPENDS python-package-buddy)
endif()
if(BUDDY_MLIR_ENABLE_PYTHON_PACKAGES)
  list(APPEND BUDDY_TEST_DEPENDS python-package-buddy-mlir python-package-buddy)
endif()

if(TARGET buddy_torch_normal)
  list(APPEND BUDDY_TEST_DEPENDS buddy_torch_normal)
endif()

add_lit_testsuite(check-tests "Running the buddy regression tests..."
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${BUDDY_TEST_DEPENDS}
  )
set_target_properties(check-tests PROPERTIES FOLDER "Tests")

# BINARY_DIR lets the per-directory check-buddy-* targets run lit on the build
# tree with --filter=<subdir>. Pointing lit at the source tree instead makes it
# load lit.cfg.py without the generated lit.site.cfg.py in front of it, and that
# config dies on config.buddy_mlir_enable_python_packages.
add_lit_testsuites(BUDDY ${CMAKE_CURRENT_SOURCE_DIR}
  BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${BUDDY_TEST_DEPENDS})

#------------------------------------------------------------------------------------
#    E2E test module
#------------------------------------------------------------------------------------

option(BUDDY_ENABLE_E2E_TESTS "Enable end-to-end (E2E) tests for Models" OFF)

if(BUDDY_ENABLE_E2E_TESTS)

  # Always enable PNG and DIP lib support
  set(BUDDY_ENABLE_PNG ON CACHE BOOL "Enable PNG support" FORCE)
  set(BUDDY_MLIR_ENABLE_DIP_LIB ON CACHE BOOL "Enable DIP library" FORCE)

  add_subdirectory(Models)
  set(BUDDY_MODELS_TEST_DEPENDS
  FileCheck count not
  buddy-opt
  buddy-translate
  mlir-runner
  buddy-lenet-run-test-cpu
  python-package-buddy
  python-package-buddy-mlir
  )

  add_lit_testsuite(check-e2e "Running E2E tests for Models directory..."
    ${CMAKE_CURRENT_BINARY_DIR}/Models
    DEPENDS ${BUDDY_MODELS_TEST_DEPENDS}
    )
  set_target_properties(check-e2e PROPERTIES FOLDER "Tests")

  add_lit_testsuites(BUDDY_MODELS ${CMAKE_CURRENT_SOURCE_DIR}/Models
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/Models
    DEPENDS ${BUDDY_MODELS_TEST_DEPENDS})

endif()
