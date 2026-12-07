get_filename_component(BUDDY_LLVM_BUILD_DIR "${LLVM_LIBRARY_DIR}" DIRECTORY)
if(BUDDY_OPENMP_RUNTIME_DIR)
  link_directories("${BUDDY_OPENMP_RUNTIME_DIR}")
endif()
link_directories(
  "${LLVM_BINARY_DIR}/runtimes/runtimes-bins/openmp/runtime/src"
  "${BUDDY_LLVM_BUILD_DIR}/runtimes/runtimes-bins/openmp/runtime/src"
)

# The model importers run at build time and load the buddy Python packages.
# Depend on the package target so an importer cannot start while the library it
# loads (libBuddyMLIRPythonCAPI) is still being linked.
if(TARGET BuddyMLIRPythonModules)
  set(BUDDY_PYTHON_IMPORT_DEPENDS BuddyMLIRPythonModules)
endif()

if(BUDDY_EXAMPLES)
  add_subdirectory(ConvOpt)
  add_subdirectory(DIPDialect)
  add_subdirectory(DAPDialect)
endif()

if(BUDDY_LLAMA_EXAMPLES)
  add_subdirectory(BuddyLlama)
endif()

if(BUDDY_DEEPSEEKR1_EXAMPLES)
  add_subdirectory(BuddyDeepSeekR1)
endif()

if(BUDDY_QWEN3_EXAMPLES)
  add_subdirectory(BuddyQwen3)
endif()

if(BUDDY_TENSORPARALLEL_EXAMPLES)
  add_subdirectory(BuddyTensorParallel)
endif()

if(BUDDY_GEMMA4_EXAMPLES)
  add_subdirectory(BuddyGemma4)
endif()

if(BUDDY_TRANSFORMER_EXAMPLES)
  add_subdirectory(BuddyTransformer)
endif()

if (BUDDY_BERT_EXAMPLES)
  add_subdirectory(BuddyBert)
endif()

if (BUDDY_LENET_EXAMPLES)
  add_subdirectory(BuddyLeNet)
endif()

if(BUDDY_WHISPER_EXAMPLES)
  add_subdirectory(BuddyWhisper)
endif()

if (BUDDY_MOBILENETV3_EXAMPLES)
  add_subdirectory(BuddyMobileNetV3)
endif()

if (BUDDY_RESNET_EXAMPLES)
  add_subdirectory(BuddyResNet18)
endif()

if (BUDDY_YOLO26_EXAMPLES)
  add_subdirectory(BuddyYOLO26)
endif()

if (BUDDY_STABLE_DIFFUSION_EXAMPLES)
  add_subdirectory(BuddyStableDiffusion)
endif()

if (BUDDY_ONEDNN_EXAMPLES)
  add_subdirectory(BuddyOneDNN)
endif()

if(BUDDY_TORQ_EXAMPLES)
  add_subdirectory(BuddyTorq)
endif()

if(BUDDY_DSL_EXAMPLES)
  message(WARNING
    "BUDDY_DSL_EXAMPLES depends on MLIR Toy example sources and is disabled.")
  set(BUDDY_DSL_EXAMPLES OFF CACHE BOOL "Build DSL examples" FORCE)
endif()

if(BUDDY_ENABLE_TESTS)
  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
    MAIN_CONFIG
    ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

  set(BUDDY_EXAMPLES_DEPENDS
    FileCheck count not
    buddy-opt
    buddy-llc
    buddy-translate
    mlir-runner
    )

  if(BUDDY_MLIR_ENABLE_PYTHON_PACKAGES)
    list(APPEND BUDDY_EXAMPLES_DEPENDS python-package-buddy-mlir python-package-buddy)
  endif()

  add_lit_testsuite(check-examples "Checking the buddy-mlir examples..."
    ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${BUDDY_EXAMPLES_DEPENDS}
    )
  set_target_properties(check-examples PROPERTIES FOLDER "Examples")

  # See tests/CMakeLists.txt: BINARY_DIR keeps the check-buddy-examples-*
  # targets on the build tree, where lit.site.cfg.py is.
  add_lit_testsuites(BUDDY-EXAMPLES ${CMAKE_CURRENT_SOURCE_DIR}
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${BUDDY_EXAMPLES_DEPENDS})
endif()
