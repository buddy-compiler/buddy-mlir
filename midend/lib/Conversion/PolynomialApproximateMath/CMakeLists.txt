add_mlir_library(PolynomialApproximateMathPass
  PolynomialApproximateMathPass.cpp

  LINK_LIBS PUBLIC
  MLIRAffineAnalysis
  MLIRAffineTransforms
  MLIRArithDialect
  MLIRMathDialect
  MLIRMathTransforms
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRIR
  MLIRPass
  MLIRTransformUtils
)
