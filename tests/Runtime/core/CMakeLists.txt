add_library(buddy-rax-dependencies-test-plugin MODULE
  RaxDependenciesTestPlugin.cpp
)
set_target_properties(buddy-rax-dependencies-test-plugin PROPERTIES
  PREFIX ""
)

_add_test_executable(buddy-rax-dependencies-test
  RaxDependenciesHandleTest.cpp
  LINK_LIBS
    buddy_runtime_rax_dependencies
    ${CMAKE_DL_LIBS}
)
target_compile_definitions(buddy-rax-dependencies-test PRIVATE
  BUDDY_RAX_DEPENDENCY_TEST_PLUGIN="$<TARGET_FILE:buddy-rax-dependencies-test-plugin>"
)
add_dependencies(buddy-rax-dependencies-test
  buddy-rax-dependencies-test-plugin
)

# Next to buddy-cli, where tests/Python/test_buddy_cli_output.py finds them.
foreach(kind text file draft)
  set(runner buddy-cli-test-runner-${kind})
  add_library(${runner} MODULE BuddyCliTestRunner.cpp)
  target_include_directories(${runner} PRIVATE
    ${BUDDY_SOURCE_DIR}/runtime/include
  )
  set_target_properties(${runner} PROPERTIES
    PREFIX ""
    SUFFIX ".so"
    LIBRARY_OUTPUT_DIRECTORY ${BUDDY_BINARY_DIR}
  )
endforeach()
target_compile_definitions(buddy-cli-test-runner-file PRIVATE FILE_OUTPUT)
target_compile_definitions(buddy-cli-test-runner-draft PRIVATE DRAFT_TOKENS)
