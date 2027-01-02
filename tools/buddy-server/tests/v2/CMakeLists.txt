# Keep the C fixture independent of C++ link interfaces. Build the host first.
add_executable(buddy-server-v2-host StandaloneTest.cpp)
target_link_libraries(buddy-server-v2-host PRIVATE buddy-server-core)
add_library(buddy-server-v2-c MODULE Standalone.c)
target_compile_features(buddy-server-v2-c PRIVATE c_std_11)
target_include_directories(buddy-server-v2-c PRIVATE
  ${BUDDY_SOURCE_DIR}/runtime/include)
add_dependencies(buddy-server-v2-c buddy-server-v2-host)
add_test(NAME buddy-server-v2-standalone COMMAND buddy-server-v2-host
  $<TARGET_FILE:buddy-server-v2-c>
  $<TARGET_FILE:buddy-server-legacy-model-plugin>
  ${CMAKE_CURRENT_BINARY_DIR}/calls.log)

add_custom_target(buddy-server-v2-tests DEPENDS
  buddy-server-v2-c buddy-server-legacy-model-plugin)

function(add_v2_test name source plugin)
  add_executable(buddy-server-v2-${name} ${source})
  target_link_libraries(buddy-server-v2-${name} PRIVATE buddy-server-core)
  add_dependencies(buddy-server-v2-tests buddy-server-v2-${name} ${plugin})
  add_test(NAME buddy-server-v2-${name} COMMAND buddy-server-v2-${name}
    $<TARGET_FILE:${plugin}> ${ARGN})
endfunction()

add_v2_test(capabilities CapabilitiesTest.cpp buddy-server-v2-c
  ${CMAKE_CURRENT_BINARY_DIR}/capabilities.log)

add_library(buddy-server-v2-registry-plugin MODULE RegistryPlugin.cpp)
target_link_libraries(buddy-server-v2-registry-plugin PRIVATE buddy_server_adapter)
add_v2_test(registry RegistryTest.cpp buddy-server-v2-registry-plugin)

add_library(buddy-server-v2-generation-plugin MODULE GenerationPlugin.cpp)
target_link_libraries(buddy-server-v2-generation-plugin PRIVATE
  buddy_server_adapter buddy_runtime_llm Threads::Threads)
add_v2_test(chat ChatTest.cpp buddy-server-v2-generation-plugin)
add_v2_test(generation GenerationTest.cpp buddy-server-v2-generation-plugin)
add_v2_test(events EventsTest.cpp buddy-server-v2-generation-plugin
  $<TARGET_FILE:buddy-server-v2-c>)
target_link_libraries(buddy-server-v2-events PRIVATE buddy_server_adapter)
add_v2_test(lifecycle LifecycleTest.cpp buddy-server-v2-c
  $<TARGET_FILE:buddy-server-v2-registry-plugin>
  ${CMAKE_CURRENT_BINARY_DIR}/lifecycle.log
  $<TARGET_FILE:buddy-server-v2-generation-plugin>)
set_tests_properties(buddy-server-v2-lifecycle PROPERTIES TIMEOUT 30)

add_library(buddy-server-v2-dual MODULE RegistryPlugin.cpp
  ../fixtures/plugins/ModelServiceFakePlugin.cpp)
target_compile_definitions(buddy-server-v2-dual PRIVATE BUDDY_FAKE_SERVICE_KIND=1)
target_link_libraries(buddy-server-v2-dual PRIVATE buddy_server_adapter)
add_library(buddy-server-v2-broken-v1 MODULE RegistryPlugin.cpp BrokenV1.c)
target_link_libraries(buddy-server-v2-broken-v1 PRIVATE buddy_server_adapter)

add_dependencies(buddy-server-v2-tests buddy-server buddy-server-v2-dual
  buddy-server-v2-broken-v1 buddy-server-model-service-fixtures)

# Exercise transient accept(2) errors without a fault hook in the server.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(buddy-server-accept-fault ../../src/buddy-server.cpp AcceptFault.c)
  target_compile_definitions(buddy-server-accept-fault PRIVATE
    BUDDY_VERSION="${BUDDY_PACKAGE_VERSION}")
  target_link_libraries(buddy-server-accept-fault PRIVATE buddy-server-core CLI11)
  target_link_options(buddy-server-accept-fault PRIVATE "LINKER:--wrap=accept")
  add_dependencies(buddy-server-v2-tests buddy-server-accept-fault)
  set(_accept_fault_args $<TARGET_FILE:buddy-server-accept-fault>
    $<TARGET_FILE:buddy-server-v2-http-plugin>)
endif()

add_test(NAME buddy-server-v2-versions COMMAND ${CMAKE_COMMAND} -E env
  "PYTHONPATH=${_BUDDY_SERVER_INTEGRATION_DIR}"
  ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/Versions.py
  $<TARGET_FILE:buddy-server> ${_RESIDENT_SERVICE_RAX}
  $<TARGET_FILE:buddy-server-resident-fake-plugin>
  $<TARGET_FILE:buddy-server-v2-registry-plugin>
  $<TARGET_FILE:buddy-server-v2-dual>
  $<TARGET_FILE:buddy-server-v2-broken-v1>
  $<TARGET_FILE:buddy-server-legacy-model-plugin> ${_accept_fault_args})
add_v2_test(prefixes PrefixesTest.cpp buddy-server-v2-registry-plugin)
target_sources(buddy-server-v2-prefixes PRIVATE Layout.c)
target_compile_features(buddy-server-v2-prefixes PRIVATE c_std_11)

add_library(buddy-server-v2-http-plugin MODULE HttpPlugin.cpp)
target_link_libraries(buddy-server-v2-http-plugin PRIVATE
  buddy_server_protocol Threads::Threads)
add_dependencies(buddy-server-v2-tests buddy-server-v2-http-plugin)

function(add_v2_http_test name script)
  add_test(NAME buddy-server-v2-${name}
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/${script}
      $<TARGET_FILE:buddy-server> ${_RESIDENT_SERVICE_RAX}
      $<TARGET_FILE:buddy-server-v2-http-plugin>)
endfunction()
add_v2_http_test(http Http.py)
add_v2_http_test(openai-sdk OpenAISDK.py)
set_tests_properties(buddy-server-v2-versions buddy-server-v2-http
  buddy-server-v2-openai-sdk PROPERTIES TIMEOUT 90)
