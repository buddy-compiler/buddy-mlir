//===----------- InitAll.cpp - Register all dialects and passes -----------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "buddy-mlir-c/InitAll.h"
#include "Conversion/LowerLinalgToAME/LowerLinalgToAME.h"
#include "Conversion/LowerLinalgToBDLAME/LowerLinalgToBDLAME.h"

#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dialect.h"

#include "Dialect/AME/AMEDialect.h"
#include "Dialect/BDLAME/BDLAMEDialect.h"
#include "Dialect/BDLAME/Transform.h"
#include "Dialect/BOSCAME/BOSCAMEDialect.h"
#include "Dialect/Bud/BudDialect.h"
#include "Dialect/DAP/DAPDialect.h"
#include "Dialect/DIP/DIPDialect.h"
#include "Dialect/Tile/TileDialect.h"
#include "Dialect/Trace/TraceDialect.h"
// Buckyball dialect is now external
#ifdef BUDDY_EXTERNAL_DIALECTS
#include "Dialect/Buckyball/BuckyballDialect.h"
#endif
#include "Dialect/Gemmini/GemminiDialect.h"
#include "Dialect/IME/IMEDialect.h"
#include "Dialect/RHAL/RHALDialect.h"
#include "Dialect/RVV/RVVDialect.h"
#include "Dialect/VIR/VIRDialect.h"
#include "Dialect/VectorExp/VectorExpDialect.h"
#include "Dialect/XSAIAME/XSAIAMEDialect.h"
#include "Dialect/XTAME/XTAMEDialect.h"

namespace mlir {
namespace buddy {
void registerConvOptimizePass();
void registerConvVectorizationPass();
void registerPointwiseConvToGemmPass();
void registerPoolingVectorizationPass();
void registerLowerBudPass();
void registerLowerDAPPass();
void registerLowerDIPPass();
void registerLowerGemminiPass();
void registerLowerLinalgToBOSCAMEPass();
void registerLowerLinalgToGemminiPass();
void registerLowerLinalgToIMEPass();
void registerLowerIMEPass();
void registerLowerXSAIAMEPass();
void registerLinalgToXSAIAMEPass();
void registerLinalgTensorMatmulPadTilePass();
void registerLowerRVVPass();
void registerLowerVectorExpPass();
void registerLinalgToVIRPass();
void registerPolynomialApproximateMathPass();
void registerVIRToVectorPass();
void registerLowerLinalgToTilePass();
#ifdef BUDDY_EXTERNAL_DIALECTS
void registerLowerTileToBuckyballPass();
void registerLowerBuckyballToBankSSAPass();
void registerAssignPhysicalBanksPass();
void registerLowerBankSSAToIntrinsicsPass();
void registerReportBankUsagePass();
void registerLowerBuckyballPass();
#endif
void registerBatchMatMulOptimizePass();
void registerMatMulOptimizePass();
void registerMatMulParallelVectorizationPass();
void registerMatMulVectorizationPass();
void registerMatMulVectorizationDecodePass();
void registerMatMulVectorizationDecodePackedPass();
void registerDequantMatMulVectorizationDecodePass();
void registerInt4DequantMatMulVectorizationDecodePass();
void registerBatchMatMulVectorizationDecodePass();
void registerTransposeOptimizationPass();
void registerSiLUFusionPass();
void registerVectorExpApproximationPass();
void registerElideWorkshareBarrierPass();
void registerBalanceParallelLoopsPass();
void registerPrefillElementwiseFusionPass();
void registerAssumeTightMemRefLayoutPass();
void registerStaticizeMemRefLayoutPass();
void registerSimplifyTosaReshapePass();
void registerSimplifyTosaMatmulScalarPass();
void registerElideMaskedTileCopiesPass();
void registerForwardMaskedLoadsPass();
void registerOptimizeMaskedTileMemoryPasses();
void registerOptimizeLinalgReductionPasses();
void registerEliminateMemRefCopyPass();
void registerEliminateLargeZeroConstantsPass();
void registerConvertTraceToLLVMPass();
} // namespace buddy
} // namespace mlir

void mlir::buddy::registerAllDialects(mlir::DialectRegistry &registry) {
  registry.insert<::buddy::boscame::BOSCAMEDialect>();
  registry.insert<::buddy::xtame::XTAMEDialect>();
  registry.insert<::buddy::ame::AMEDialect>();
  registry.insert<::buddy::bdlame::BDLAMEDialect>();
  registry.insert<::buddy::xsaiame::XSAIAMEDialect>();
  registry.insert<::buddy::bud::BudDialect>();
  registry.insert<::buddy::dap::DAPDialect>();
  registry.insert<::buddy::dip::DIPDialect>();
  registry.insert<::buddy::tile::TileDialect>();
  registry.insert<::buddy::trace::BuddyTraceDialect>();
#ifdef BUDDY_EXTERNAL_DIALECTS
  registry.insert<::buddy::buckyball::BuckyballDialect>();
#endif
  registry.insert<::buddy::gemmini::GemminiDialect>();
  registry.insert<::buddy::ime::IMEDialect>();
  registry.insert<::buddy::rhal::RHALDialect>();
  registry.insert<::buddy::rvv::RVVDialect>();
  registry.insert<::buddy::vir::VIRDialect>();
  registry.insert<::buddy::vector_exp::VectorExpDialect>();
}

void mlir::buddy::registerAllPasses() {
  mlir::buddy::registerConvOptimizePass();
  mlir::buddy::registerConvVectorizationPass();
  mlir::buddy::registerPointwiseConvToGemmPass();
  mlir::buddy::registerPoolingVectorizationPass();
  mlir::buddy::registerLowerBudPass();
  mlir::buddy::registerLowerDAPPass();
  mlir::buddy::registerLowerDIPPass();
  mlir::buddy::registerLowerLinalgToTilePass();
#ifdef BUDDY_EXTERNAL_DIALECTS
  mlir::buddy::registerLowerTileToBuckyballPass();
  mlir::buddy::registerLowerBuckyballToBankSSAPass();
  mlir::buddy::registerAssignPhysicalBanksPass();
  mlir::buddy::registerLowerBankSSAToIntrinsicsPass();
  mlir::buddy::registerReportBankUsagePass();
  mlir::buddy::registerLowerBuckyballPass();
#endif
  mlir::buddy::registerLowerGemminiPass();
  mlir::buddy::registerLowerLinalgToBOSCAMEPass();
  mlir::buddy::registerLowerLinalgToAMEPass();
  mlir::buddy::registerLowerLinalgToBDLAMEPass();
  mlir::buddy::registerLowerLinalgToGemminiPass();
  mlir::buddy::registerLowerLinalgToIMEPass();
  mlir::buddy::registerLowerIMEPass();
  mlir::buddy::registerLowerBDLAMEPass();
  mlir::buddy::registerLowerXSAIAMEPass();
  mlir::buddy::registerLinalgToXSAIAMEPass();
  mlir::buddy::registerLinalgTensorMatmulPadTilePass();
  mlir::buddy::registerLowerRVVPass();
  mlir::buddy::registerLowerVectorExpPass();
  mlir::buddy::registerLinalgToVIRPass();
  mlir::buddy::registerPolynomialApproximateMathPass();
  mlir::buddy::registerVIRToVectorPass();
  mlir::buddy::registerBatchMatMulOptimizePass();
  mlir::buddy::registerMatMulOptimizePass();
  mlir::buddy::registerMatMulParallelVectorizationPass();
  mlir::buddy::registerMatMulVectorizationPass();
  mlir::buddy::registerMatMulVectorizationDecodePass();
  mlir::buddy::registerMatMulVectorizationDecodePackedPass();
  mlir::buddy::registerDequantMatMulVectorizationDecodePass();
  mlir::buddy::registerInt4DequantMatMulVectorizationDecodePass();
  mlir::buddy::registerBatchMatMulVectorizationDecodePass();
  mlir::buddy::registerTransposeOptimizationPass();
  mlir::buddy::registerSiLUFusionPass();
  mlir::buddy::registerVectorExpApproximationPass();
  mlir::buddy::registerElideWorkshareBarrierPass();
  mlir::buddy::registerBalanceParallelLoopsPass();
  mlir::buddy::registerPrefillElementwiseFusionPass();
  mlir::buddy::registerAssumeTightMemRefLayoutPass();
  mlir::buddy::registerStaticizeMemRefLayoutPass();
  mlir::buddy::registerSimplifyTosaReshapePass();
  mlir::buddy::registerSimplifyTosaMatmulScalarPass();
  mlir::buddy::registerElideMaskedTileCopiesPass();
  mlir::buddy::registerForwardMaskedLoadsPass();
  mlir::buddy::registerOptimizeMaskedTileMemoryPasses();
  mlir::buddy::registerOptimizeLinalgReductionPasses();
  mlir::buddy::registerEliminateMemRefCopyPass();
  mlir::buddy::registerEliminateLargeZeroConstantsPass();
  mlir::buddy::registerConvertTraceToLLVMPass();
}
