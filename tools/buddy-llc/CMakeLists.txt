# LLVM provides the implementation of llc as a library for other tools.
if(NOT TARGET LLVMLlcDriver)
  message(FATAL_ERROR
    "The configured LLVM package does not export the LLVMLlcDriver library.")
endif()

set(LLVM_LINK_COMPONENTS
  AllTargetsAsmParsers
  AllTargetsCodeGens
  AllTargetsDescs
  AllTargetsInfos
  Analysis
  AsmPrinter
  CodeGen
  CodeGenTypes
  Core
  IPO
  IRPrinter
  IRReader
  MC
  MIRParser
  Passes
  Plugins
  Remarks
  ScalarOpts
  SelectionDAG
  Support
  Target
  TargetParser
  TransformUtils
  Vectorize
  )

add_llvm_tool(buddy-llc
  buddy-llc.cpp

  SUPPORT_PLUGINS
  )
llvm_update_compile_flags(buddy-llc)
target_link_libraries(buddy-llc PRIVATE LLVMLlcDriver)

export_executable_symbols_for_plugins(buddy-llc)
