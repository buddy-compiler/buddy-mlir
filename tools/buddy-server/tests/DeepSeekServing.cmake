# Production adapter/plugin with only generated model execution replaced.
set(_deepseek_sources
  ${BUDDY_SOURCE_DIR}/models/deepseek_r1/DeepSeekR1ResidentModel.cpp
  ${BUDDY_SOURCE_DIR}/models/deepseek_r1/DeepSeekR1RawCodec.cpp)
add_library(buddy-server-deepseek-scripted-plugin MODULE
  ${_deepseek_sources}
  ${BUDDY_SOURCE_DIR}/models/deepseek_r1/DeepSeekR1ResidentModelPlugin.cpp)
target_include_directories(buddy-server-deepseek-scripted-plugin BEFORE PRIVATE
  ${BUDDY_SOURCE_DIR}/tests/Runtime/llm/Inputs/deepseek-resident
  ${BUDDY_SOURCE_DIR}/models/deepseek_r1/include)
target_link_libraries(buddy-server-deepseek-scripted-plugin PRIVATE
  buddy_runtime_llm LLVMSupport)

add_executable(buddy-server-deepseek-plugin-test unit/DeepSeekServingPluginTest.cpp)
target_link_libraries(buddy-server-deepseek-plugin-test PRIVATE buddy-server-core)
add_test(NAME buddy-server-deepseek-production-plugin
  COMMAND buddy-server-deepseek-plugin-test
    $<TARGET_FILE:buddy-server-deepseek-scripted-plugin>
    ${BUDDY_SOURCE_DIR}/examples/BuddyDeepSeekR1/vocab.txt
    ${BUDDY_SOURCE_DIR}/examples/BuddyDeepSeekR1/deepseek-r1.json
    ${CMAKE_CURRENT_BINARY_DIR}/deepseek-plugin-test)
set_tests_properties(buddy-server-deepseek-production-plugin PROPERTIES TIMEOUT 60)
add_dependencies(buddy-server-deepseek-plugin-test buddy-server-deepseek-scripted-plugin)

add_test(NAME buddy-server-deepseek-production-http
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/integration/DeepSeekServingIntegrationTest.py
    $<TARGET_FILE:buddy-server> $<TARGET_FILE:rax-pack>
    $<TARGET_FILE:buddy-server-deepseek-scripted-plugin>
    ${BUDDY_SOURCE_DIR}/examples/BuddyDeepSeekR1/vocab.txt
    ${BUDDY_SOURCE_DIR}/examples/BuddyDeepSeekR1/deepseek-r1.json
    ${CMAKE_CURRENT_BINARY_DIR}/deepseek-http-test)
set_tests_properties(buddy-server-deepseek-production-http PROPERTIES TIMEOUT 90)
list(APPEND BUDDY_SERVER_FIXTURE_TARGETS buddy-server-deepseek-plugin-test)

# A plugin built against the actual pre-extension header, not current DTOs.
add_library(buddy-server-frozen-v1-plugin MODULE fixtures/plugins/FrozenV1Plugin.cpp)
target_compile_features(buddy-server-frozen-v1-plugin PRIVATE cxx_std_17)
add_executable(buddy-server-generation-contract-test unit/GenerationContractTest.cpp)
target_link_libraries(buddy-server-generation-contract-test PRIVATE buddy-server-core)
add_dependencies(buddy-server-generation-contract-test buddy-server-frozen-v1-plugin)
add_test(NAME buddy-server-generation-contract
  COMMAND buddy-server-generation-contract-test $<TARGET_FILE:buddy-server-frozen-v1-plugin>)
list(APPEND BUDDY_SERVER_FIXTURE_TARGETS buddy-server-generation-contract-test)
