if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
  set(THREADS_PREFER_PTHREAD_FLAG TRUE)
  find_package(Threads REQUIRED)

  add_library(buddy_trace STATIC
    BuddyTrace.c
  )

  target_include_directories(buddy_trace PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include/buddy-mlir/trace>
  )

  if(CMAKE_THREAD_LIBS_INIT)
    target_link_libraries(buddy_trace PRIVATE ${CMAKE_THREAD_LIBS_INIT})
  endif()

  target_compile_features(buddy_trace PRIVATE c_std_11)

  install(FILES BuddyTrace.h
          DESTINATION include/buddy-mlir/trace
          COMPONENT buddy_runtime)
  install(TARGETS buddy_trace
          EXPORT BuddyMLIRTargets
          COMPONENT buddy_runtime)
endif()
