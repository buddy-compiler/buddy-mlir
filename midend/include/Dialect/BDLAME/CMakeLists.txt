add_mlir_dialect(BDLAME bdlame)

set(MLIR_BINARY_DIR "${PROJECT_BINARY_DIR}")
add_mlir_doc(BDLAME BDLAME Dialects/ -gen-dialect-doc -dialect=bdlame)
