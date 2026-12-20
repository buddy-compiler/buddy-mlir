add_subdirectory(CAPI)
add_subdirectory(Dialect)
add_subdirectory(Analysis)
add_subdirectory(Conversion)
add_subdirectory(Target)
add_subdirectory(Utils)


get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
set(LinkedLibs
  MLIRFuncDialect
  MLIRIR
  MLIRSupport
  BuddyKernelContract
  ${extension_libs}

  BuddyBOSCAME
  BuddyBOSCAMETransforms
  BuddyXTAME
  BuddyXTAMETransforms
  BuddyAME
  BuddyAMETransforms
  BuddyBDLAME
  BuddyBDLAMETransforms
  BuddyXSAIAME
  BuddyXSAIAMETransforms
  BuddyRHAL
  BuddyTile
  VIR
  ConvOptimization
  CBConvVectorization
  LowerBudPass
  LowerDAPPass
  LowerDIPPass
  LowerLinalgToTilePass
  LowerGemminiPass
  LowerLinalgToBOSCAMEPass
  LowerLinalgToAMEPass
  LowerLinalgToBDLAMEPass
  LowerLinalgToGemminiPass
  LowerLinalgToIMEPass
  LinalgToXSAIAMEPass
  LowerIMEPass
  LowerRVVPass
  LowerVectorExpPass
  LinalgToVIRPass
  PolynomialApproximateMathPass
  VIRToVectorPass
  MatMulOptimization
  BatchMatMulOptimization
  MatMulParallelVectorization
  TransposeOptimization
  TosaElementwiseFusion
  BuddyOpenMPTransforms
  AssumeTightMemRefLayoutPass
  StaticizeMemRefLayoutPass
  ElideMaskedTileCopiesPass
  OptimizeMaskedTileMemoryPasses
  OptimizeLinalgReductionPasses
  EliminateMemRefCopyPass
  EliminateLargeZeroConstants
  TraceInsert
  GraphRedundancyElimination
)

if(BUDDY_ENABLE_EXTERNAL_DIALECTS)
  list(APPEND LinkedLibs
    LowerTileToBuckyballPass
    LowerBuckyballPass
  )
endif()

add_mlir_library(BuddyMLIRInitAll
  InitAll.cpp

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  ${LinkedLibs}
)
