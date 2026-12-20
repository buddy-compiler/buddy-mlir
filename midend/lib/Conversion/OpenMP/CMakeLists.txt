add_mlir_library(BuddyOpenMPTransforms
  ElideWorkshareBarrier.cpp
  BalanceParallelLoops.cpp

  LINK_LIBS PUBLIC
  MLIRAffineAnalysis
  MLIRAffineDialect
  MLIRAffineUtils
  MLIRArithDialect
  MLIRFuncDialect
  MLIROpenMPDialect
  MLIRPass
)
