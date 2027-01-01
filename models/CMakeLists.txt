if(BUDDY_BUILD_QWEN3_MODEL)
  add_subdirectory(qwen3)
endif()

if(BUDDY_BUILD_DEEPSEEK_R1_MODEL)
  add_subdirectory(deepseek_r1)
endif()

if(BUDDY_BUILD_LLAMA31_TT_MODEL OR BUDDY_BUILD_LLAMA32_TT_MODEL)
  add_subdirectory(llama31_tt)
endif()

if(BUDDY_BUILD_WHISPER_MODEL)
  add_subdirectory(whisper)
endif()

if(BUDDY_BUILD_QWEN3_VL_MODEL)
  add_subdirectory(qwen3_vl)
endif()

if(BUDDY_BUILD_QWEN3_VL_MOE_MODEL)
  add_subdirectory(qwen3_vl_moe)
endif()

if(BUDDY_BUILD_QWEN4_MOE_MODEL)
  add_subdirectory(qwen4_moe)
endif()

if(BUDDY_BUILD_BGE_M3_MODEL)
  add_subdirectory(bge_m3)
endif()

if(BUDDY_BUILD_PROTEINGLM_MODEL)
  add_subdirectory(proteinglm)
endif()

if(BUDDY_BUILD_PADDLEOCR_MODEL)
  add_subdirectory(paddleocr)
endif()

if(BUDDY_BUILD_LTX_VIDEO_MODEL)
  add_subdirectory(ltx_video)
endif()

if(BUDDY_BUILD_YOLOV8_MODEL)
  add_subdirectory(yolov8)
endif()

if(BUDDY_BUILD_MMS_MODEL)
  add_subdirectory(mms)
endif()
