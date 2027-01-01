# Each side of the ABI links its own copy. No JSON objects cross the DSO.
add_library(buddy_server_protocol STATIC
  Protocol.cpp
  Json.cpp
  Chat.cpp
  Rules.cpp
  Capabilities.cpp)
target_link_libraries(buddy_server_protocol PUBLIC buddy_runtime_core LLVMSupport)
target_link_directories(buddy_server_protocol PUBLIC ${LLVM_LIBRARY_DIR})
set_target_properties(buddy_server_protocol PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(buddy_server_adapter STATIC PluginAdapter.cpp Events.cpp Generation.cpp)
target_link_libraries(buddy_server_adapter PUBLIC buddy_server_protocol)
set_target_properties(buddy_server_adapter PROPERTIES POSITION_INDEPENDENT_CODE ON)
