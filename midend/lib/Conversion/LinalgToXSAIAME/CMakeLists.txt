add_mlir_library(LinalgToXSAIAMEPass
  LinalgTensorMatmulPadTilePass.cpp
  LinalgToXSAIAMEPass.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRTransforms
  BuddyXSAIAME
)
