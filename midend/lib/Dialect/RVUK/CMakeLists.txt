add_mlir_dialect_library(BuddyRVUK
  RVUK.cpp
  GemmLowering.cpp
  GemmSchedule.cpp
  GemmFusion.cpp
  DEPENDS MLIRRVUKIncGen BuddyRVUKAttributesIncGen
  LINK_LIBS PUBLIC MLIRArithDialect MLIRFuncDialect MLIRLinalgDialect
                   MLIRLLVMDialect MLIRMemRefDialect MLIRPass MLIRTensorDialect
                   MLIRSCFDialect MLIRBufferizationDialect
)
