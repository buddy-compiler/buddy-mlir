add_mlir_library(LowerLinalgToBDLAMEPass
  LowerLinalgToBDLAME.cpp

  LINK_LIBS PUBLIC
  BuddyBDLAME
  MLIRAnalysis
  MLIRArithDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
)
