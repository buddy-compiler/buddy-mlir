//====- buddy-opt.cpp - The driver of buddy-mlir --------------------------===//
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
//
// This file is the dialects and optimization driver of buddy-mlir project.
//
//===----------------------------------------------------------------------===//

#include "Conversion/LowerLinalgToAME/LowerLinalgToAME.h"
#include "Conversion/LowerLinalgToBDLAME/LowerLinalgToBDLAME.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"

#include "AME/AMEDialect.h"
#include "AME/AMEOps.h"
#include "AME/Transform.h"
#include "BDLAME/BDLAMEDialect.h"
#include "BDLAME/Transform.h"
#include "BOSCAME/BOSCAMEDialect.h"
#include "BOSCAME/BOSCAMEOps.h"
#include "BOSCAME/Transform.h"
#include "Bud/BudDialect.h"
#include "Bud/BudOps.h"
#include "DAP/DAPDialect.h"
#include "DAP/DAPOps.h"
#include "DIP/DIPDialect.h"
#include "DIP/DIPOps.h"
#include "RVUK/RVUK.h"
#include "Tile/TileDialect.h"
#include "Tile/TileOps.h"
#include "Trace/TraceDialect.h"
#include "Trace/TraceOps.h"
#include "Trace/Transforms/BufferizableOpInterfaceImpl.h"
#ifdef BUDDY_EXTERNAL_DIALECTS
#include "Dialect/Buckyball/BuckyballDialect.h"
#include "Dialect/Buckyball/BuckyballOps.h"
#endif
#include "GPU/TransformOps.h"
#include "Gemmini/GemminiDialect.h"
#include "Gemmini/GemminiOps.h"
#include "IME/IMEDialect.h"
#include "IME/IMEOps.h"
#include "RVV/RVVDialect.h"
#include "VIR/VIRAttrs.h"
#include "VIR/VIRDialect.h"
#include "VIR/VIROps.h"
#include "VIR/VIRTypes.h"
#include "VectorExp/VectorExpDialect.h"
#include "VectorExp/VectorExpOps.h"
#include "XSAIAME/Transform.h"
#include "XSAIAME/XSAIAMEDialect.h"
#include "XSAIAME/XSAIAMEOps.h"
#include "XTAME/Transform.h"
#include "XTAME/XTAMEDialect.h"
#include "XTAME/XTAMEOps.h"

namespace mlir {
namespace buddy {
void registerConvVectorizationPass();
void registerPointwiseConvToGemmPass();
void registerPointwiseConvToGemmForNhwcFhwcPass();
void registerPoolingVectorizationPass();
void registerPoolingNhwcMaxVectorizationPass();
void registerLowerBudPass();
void registerLowerDIPPass();
void registerRVProfInstrumentationPass();
void registerLowerRVProfPass();
void registerBatchMatMulOptimizePass();
void registerBatchMatMulTileOptimizePass();
void registerBatchMatMuSCFOptimize();
void registerBatchMatMulTransVecPass();
void registerBatchMatMulVectorizationDecodePass();
void registerLowerDAPPass();
void registerExtendDAPPass();
void registerDAPVectorizePass();
void registerLowerRVVPass();
void registerMatMulOptimizePass();
void registerMatMulVectorizationPass();
void registerMatMulVectorizationDecodePass();
void registerMatMulVectorizationDecodePackedPass();
void registerDequantMatMulVectorizationDecodePass();
void registerInt4DequantMatMulVectorizationDecodePass();
void registerMatMulParallelVectorizationTilingPass();
void registerMatMulParallelVectorizationPass();
void registerMatMulTransposeBUnrollVecPass();
void registerMatmulAMXPass();
void registerTransposeOptimizationPass();
void registerConvOptimizePass();
void registerConvNhwcFhwcOptimizePass();
void registerConvNhwcFhwcTileOptimizePass();
void registerDepthwiseConv2DNhwcHwcOptimizePass();
void registerLowerVectorExpPass();
void registerLowerLinalgToTilePass();
#ifdef BUDDY_EXTERNAL_DIALECTS
void registerLowerTileToBuckyballPass();
void registerLowerBuckyballToBankSSAPass();
void registerAssignPhysicalBanksPass();
void registerLowerBankSSAToIntrinsicsPass();
void registerReportBankUsagePass();
void registerLowerBuckyballPass();
#endif
void registerLowerGemminiPass();
void registerLowerLinalgToBOSCAMEPass();
void registerLowerLinalgToGemminiPass();
void registerLowerLinalgToIMEPass();
void registerLowerIMEPass();
void registerLowerXSAIAMEPass();
void registerLinalgToXSAIAMEPass();
void registerLinalgTensorMatmulPadTilePass();
void registerLowerAMEPass();
void registerLowerXTAMEPass();
void registerLowerBOSCAMEPass();
void registerLowerBOSCAMETilePass();
void registerBOSCAMESpmDmaCheckPass();
void registerAssumeTightMemRefLayoutPass();
void registerStaticizeMemRefLayoutPass();
void registerConvertMemcpyToGPUPass();
void registerConvertStridedMemrefCopyToLinalgPass();
void registerLegalizeShmemOutliningPass();
void registerMatMulTransposeBVecPass();
void registerMatMulTransposeBVecDecodePass();
void registerVectorizeFP16BatchMatmulPass();
void registerFuseMatMulTransposeBPass();
void registerLegalizeShmemOutliningPass();
void registerVIRSchedulePass();
void registerVIRToVectorPass();
void registerLinalgToVIRPass();
void registerPolynomialApproximateMathPass();
void registerMatMulVectorizationBLISPass();
void registerSimplifyTosaReshapePass();
void registerSiLUFusionPass();
void registerVectorExpApproximationPass();
void registerFuseAttentionSoftmaxPass();
void registerLowerVectorSoftmaxErfPass();
void registerPrefillElementwiseFusionPass();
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

namespace buddy {
namespace contract {
void registerKernelContractPasses();
} // namespace contract
namespace boscame {
void registerBOSCAMEPlanPasses();
void registerBOSCAMEPlanEmissionPasses();
} // namespace boscame
} // namespace buddy

int main(int argc, char **argv) {
  // Register all MLIR passes.
  mlir::registerAllPasses();
  buddy::rvuk::registerGemmPasses();
  mlir::buddy::registerPointwiseConvToGemmPass();
  // Register Vectorization of Convolution.
  mlir::buddy::registerConvVectorizationPass();
  // Register Vectorization of Pooling.
  mlir::buddy::registerPoolingVectorizationPass();
  // Register Vectorization of Pooling Nhwc Max.
  mlir::buddy::registerPoolingNhwcMaxVectorizationPass();
  mlir::buddy::registerLowerBudPass();
  mlir::buddy::registerLowerDIPPass();
  mlir::buddy::registerRVProfInstrumentationPass();
  mlir::buddy::registerLowerRVProfPass();
  mlir::buddy::registerLowerDAPPass();
  mlir::buddy::registerExtendDAPPass();
  // Register Vectorization of DAP Dialect.
  mlir::buddy::registerDAPVectorizePass();
  mlir::buddy::registerLowerRVVPass();
  mlir::buddy::registerLowerVectorExpPass();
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
  mlir::buddy::registerLowerAMEPass();
  mlir::buddy::registerLowerBDLAMEPass();
  mlir::buddy::registerLowerXSAIAMEPass();
  mlir::buddy::registerLinalgToXSAIAMEPass();
  mlir::buddy::registerLinalgTensorMatmulPadTilePass();
  mlir::buddy::registerLowerXTAMEPass();
  mlir::buddy::registerLowerBOSCAMEPass();
  mlir::buddy::registerLowerBOSCAMETilePass();
  mlir::buddy::registerBOSCAMESpmDmaCheckPass();
  buddy::boscame::registerBOSCAMEPlanPasses();
  buddy::boscame::registerBOSCAMEPlanEmissionPasses();
  buddy::contract::registerKernelContractPasses();

  // Register Several Optimize Pass.
  mlir::buddy::registerMatMulVectorizationBLISPass();
  mlir::buddy::registerMatMulOptimizePass();
  mlir::buddy::registerBatchMatMulOptimizePass();
  mlir::buddy::registerBatchMatMulTileOptimizePass();
  mlir::buddy::registerBatchMatMuSCFOptimize();
  mlir::buddy::registerBatchMatMulTransVecPass();
  mlir::buddy::registerBatchMatMulVectorizationDecodePass();
  mlir::buddy::registerMatMulParallelVectorizationTilingPass();
  mlir::buddy::registerMatMulVectorizationPass();
  mlir::buddy::registerMatMulVectorizationDecodePass();
  mlir::buddy::registerMatMulVectorizationDecodePackedPass();
  mlir::buddy::registerDequantMatMulVectorizationDecodePass();
  mlir::buddy::registerInt4DequantMatMulVectorizationDecodePass();
  mlir::buddy::registerMatMulParallelVectorizationPass();
  mlir::buddy::registerMatMulTransposeBUnrollVecPass();
  mlir::buddy::registerMatmulAMXPass();
  mlir::buddy::registerTransposeOptimizationPass();
  mlir::buddy::registerConvOptimizePass();
  mlir::buddy::registerConvNhwcFhwcOptimizePass();
  mlir::buddy::registerConvNhwcFhwcTileOptimizePass();
  mlir::buddy::registerDepthwiseConv2DNhwcHwcOptimizePass();
  mlir::buddy::registerAssumeTightMemRefLayoutPass();
  mlir::buddy::registerStaticizeMemRefLayoutPass();
  mlir::buddy::registerMatMulTransposeBVecPass();
  mlir::buddy::registerMatMulTransposeBVecDecodePass();
  mlir::buddy::registerVectorizeFP16BatchMatmulPass();
  mlir::buddy::registerFuseMatMulTransposeBPass();
  mlir::buddy::registerVIRSchedulePass();
  mlir::buddy::registerVIRToVectorPass();
  mlir::buddy::registerLinalgToVIRPass();
  mlir::buddy::registerPolynomialApproximateMathPass();
  // Register minimal TOSA reshape simplification pass.
  mlir::buddy::registerSimplifyTosaReshapePass();
  // Register tosa.matmul(K=1,J=1) -> tosa.mul rewrite.
  mlir::buddy::registerSimplifyTosaMatmulScalarPass();
  mlir::buddy::registerElideMaskedTileCopiesPass();
  mlir::buddy::registerForwardMaskedLoadsPass();
  mlir::buddy::registerOptimizeMaskedTileMemoryPasses();
  mlir::buddy::registerOptimizeLinalgReductionPasses();
  // Register eliminate redundant memref.copy pass.
  mlir::buddy::registerEliminateMemRefCopyPass();
  // Register eliminate large zero constants pass.
  mlir::buddy::registerEliminateLargeZeroConstantsPass();
  // Register trace conversion pipeline.
  mlir::buddy::registerConvertTraceToLLVMPass();
  mlir::buddy::registerSiLUFusionPass();
  mlir::buddy::registerVectorExpApproximationPass();
  mlir::buddy::registerFuseAttentionSoftmaxPass();
  mlir::buddy::registerLowerVectorSoftmaxErfPass();
  mlir::buddy::registerPrefillElementwiseFusionPass();
  // Register gpu passes
  mlir::buddy::registerConvertMemcpyToGPUPass();
  mlir::buddy::registerConvertStridedMemrefCopyToLinalgPass();
  mlir::buddy::registerLegalizeShmemOutliningPass();

  mlir::DialectRegistry registry;
  // Register all MLIR core dialects.
  registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  buddy::trace::registerBufferizableOpInterfaceExternalModels(registry);
  // Register dialects in buddy-mlir project.
  // clang-format off
  registry.insert<buddy::bud::BudDialect,
                  buddy::dip::DIPDialect,
                  buddy::dap::DAPDialect,
                  buddy::rvprof::RVProfDialect,
                  buddy::rvv::RVVDialect,
                  buddy::vector_exp::VectorExpDialect,
                  buddy::vir::VIRDialect,
                  buddy::gemmini::GemminiDialect,
                  buddy::boscame::BOSCAMEDialect,
                  buddy::xtame::XTAMEDialect,
                  buddy::ame::AMEDialect,
                  buddy::bdlame::BDLAMEDialect,
                  buddy::tile::TileDialect,
                  buddy::trace::BuddyTraceDialect,
                  buddy::rvuk::RVUKDialect,
                  buddy::ime::IMEDialect,
                  buddy::xsaiame::XSAIAMEDialect>();
  // clang-format on
#ifdef BUDDY_EXTERNAL_DIALECTS
  registry.insert<buddy::buckyball::BuckyballDialect>();
#endif

  mlir::buddy::registerBuddyGPUTransformOps(registry);

  return mlir::failed(
      mlir::MlirOptMain(argc, argv, "buddy-mlir optimizer driver", registry));
}
