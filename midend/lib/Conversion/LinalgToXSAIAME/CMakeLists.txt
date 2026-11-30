add_mlir_library(LinalgToXSAIAMEPass
  LinalgToXSAIAMEPass.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTransforms
  BuddyXSAIAME
)
