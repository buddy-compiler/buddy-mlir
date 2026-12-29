add_mlir_library(BuddyBDLAMETransforms
  LegalizeForLLVMExport.cpp

  DEPENDS
  MLIRBDLAMEIncGen

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  BuddyBDLAME
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPass
  MLIRTransformUtils
)
