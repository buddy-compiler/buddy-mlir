add_mlir_dialect_library(BuddyBDLAME
  BDLAMEDialect.cpp

  DEPENDS
  MLIRBDLAMEIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRLLVMDialect
)
