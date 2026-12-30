# Two model libraries that differ in the marker only, as those compiled for two
# video sizes from the same weights do.
foreach(size a b)
  add_library(buddy-ltx-test-model-${size} MODULE LtxTestModel.cpp)
  target_compile_definitions(buddy-ltx-test-model-${size} PRIVATE
    MARKER=ltx_model_abi1_${size})
endforeach()

_add_test_executable(buddy-ltx-package-test
  LtxPackageTest.cpp
  LINK_LIBS
    ${CMAKE_DL_LIBS}
)
target_include_directories(buddy-ltx-package-test PRIVATE
  ${BUDDY_SOURCE_DIR}/models/ltx_video/include
)
target_compile_definitions(buddy-ltx-package-test PRIVATE
  MODEL_A="$<TARGET_FILE:buddy-ltx-test-model-a>"
  MODEL_B="$<TARGET_FILE:buddy-ltx-test-model-b>"
)
add_dependencies(buddy-ltx-package-test
  buddy-ltx-test-model-a
  buddy-ltx-test-model-b
)
