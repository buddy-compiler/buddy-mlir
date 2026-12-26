add_mlir_library(BuddyAMETransforms
  LegalizeForLLVMExport.cpp
  VerifyDescriptors.cpp

  DEPENDS
  MLIRAMEIncGen

  LINK_LIBS PUBLIC
  BuddyAME
  MLIRAnalysis
  MLIRArithDialect
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPass
  MLIRTransforms
  MLIRUBDialect
)
