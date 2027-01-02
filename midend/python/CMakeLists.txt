include(AddMLIRPython)

# Specifies that all MLIR packages are co-located under the `mlir_standalone`
# top level package (the API has been embedded in a relocatable way).
# TODO: Add an upstream cmake param for this vs having a global here.
add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=buddy_mlir.")

set(MLIR_BINDINGS_PYTHON_NB_DOMAIN "buddy_mlir")

################################################################################
# Structural groupings.
################################################################################

declare_mlir_python_sources(BuddyMLIRPythonSources)
declare_mlir_python_sources(BuddyMLIRPythonSources.Dialects
  ADD_TO_PARENT BuddyMLIRPythonSources)

################################################################################
# Dialect bindings
################################################################################

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/BudBinding.td
  SOURCES
    dialects/bud.py
  DIALECT_NAME bud)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/DAPBinding.td
  SOURCES
    dialects/dap.py
  DIALECT_NAME dap)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/DIPBinding.td
  SOURCES
    dialects/dip.py
  DIALECT_NAME dip)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/GemminiBinding.td
  SOURCES
    dialects/gemmini.py
  DIALECT_NAME gemmini)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/IMEBinding.td
  SOURCES
    dialects/ime.py
  DIALECT_NAME ime)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/RVVBinding.td
  SOURCES
    dialects/rvv.py
  DIALECT_NAME rvv)


declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/VectorExpBinding.td
  SOURCES
    dialects/vector_exp.py
  DIALECT_NAME vector_exp)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/VIRBinding.td
  SOURCES
    dialects/vir.py
  DIALECT_NAME vir)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BuddyMLIRPythonSources.Dialects
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/buddy_mlir"
  TD_FILE dialects/XSAIAMEBinding.td
  SOURCES
    dialects/xsai_ame.py
  DIALECT_NAME xsai_ame)

################################################################################
# Python extensions.
# The sources for these are all in lib/python/Bindings, but since they have to
# be rebuilt for each package and integrate with the source setup here, we
# just reference them here instead of having ordered, cross package target
# dependencies.
################################################################################

set(PYTHON_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lib/Bindings/Python")

declare_mlir_python_extension(BuddyMLIRPythonSources.Extension
  MODULE_NAME _mlirRegisterEverything
  ROOT_DIR "${PYTHON_SOURCE_DIR}"
  ADD_TO_PARENT BuddyMLIRPythonSources
  SOURCES
    RegisterEverything.cpp
  PRIVATE_LINK_LIBS
    LLVMSupport
  EMBED_CAPI_LINK_LIBS
    BuddyMLIRCAPI
    MLIRCAPIConversion
    MLIRCAPITransforms
)

# The DynamicVectorType and ScalingFactorAttr classes of the vir dialect.
declare_mlir_python_extension(BuddyMLIRPythonSources.Dialects.vir.Extension
  MODULE_NAME _buddyDialectsVIR
  ROOT_DIR "${PYTHON_SOURCE_DIR}"
  ADD_TO_PARENT BuddyMLIRPythonSources
  SOURCES
    DialectVIR.cpp
  EMBED_CAPI_LINK_LIBS
    BuddyMLIRCAPI
    MLIRCAPIIR
)

# The TileType and SyncType classes of the xsai_ame dialect.
declare_mlir_python_extension(BuddyMLIRPythonSources.Dialects.xsai_ame.Extension
  MODULE_NAME _buddyDialectsXSAIAME
  ROOT_DIR "${PYTHON_SOURCE_DIR}"
  ADD_TO_PARENT BuddyMLIRPythonSources
  SOURCES
    DialectXSAIAME.cpp
  EMBED_CAPI_LINK_LIBS
    BuddyMLIRCAPI
    MLIRCAPIIR
)

################################################################################
# Common CAPI dependency DSO.
# All python extensions must link through one DSO which exports the CAPI, and
# this must have a globally unique name amongst all embeddors of the python
# library since it will effectively have global scope.
#
# The presence of this aggregate library is part of the long term plan, but its
# use needs to be made more flexible.
#
# TODO: Upgrade to the aggregate utility in https://reviews.llvm.org/D106419
# once ready.
################################################################################

# MLIRPythonSources already contains the core _mlir extension through
# MLIRPythonSources.Core. Do not list MLIRPythonExtension.Core separately here,
# otherwise the generated buddy_mlir._mlir_libs._mlir module may miss core
# submodules such as ir on some platforms.
set(BUDDY_MLIR_PYTHON_DECLARED_SOURCES
  BuddyMLIRPythonSources
  MLIRPythonSources
)

add_mlir_python_common_capi_library(BuddyMLIRPythonCAPI
  OUTPUT_DIRECTORY "${BUDDY_BUILD_DIR}/python_packages/buddy_mlir/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../.."
  DECLARED_SOURCES
    ${BUDDY_MLIR_PYTHON_DECLARED_SOURCES}
)

################################################################################
# Instantiation of all Python modules
################################################################################
link_directories(${LLVM_BINARY_DIR}/tools/mlir/python_packages/mlir_core/mlir/_mlir_libs/)

add_mlir_python_modules(BuddyMLIRPythonModules
  ROOT_PREFIX "${BUDDY_BUILD_DIR}/python_packages/buddy_mlir"
  INSTALL_PREFIX "python_packages/buddy_mlir"
  DECLARED_SOURCES
    ${BUDDY_MLIR_PYTHON_DECLARED_SOURCES}
  COMMON_CAPI_LINK_LIBS
    BuddyMLIRPythonCAPI
  )

add_custom_target(python-package-buddy-mlir
  ALL
  DEPENDS BuddyMLIRPythonModules)
