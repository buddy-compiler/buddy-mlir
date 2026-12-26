//===- LowerLinalgToBDLAME.h - Linalg to BDLAME lowering ------------------===//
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

#ifndef BUDDY_CONVERSION_LOWERLINALGTOBDLAME_H
#define BUDDY_CONVERSION_LOWERLINALGTOBDLAME_H

#include <memory>

namespace mlir {
class Pass;
namespace buddy {

/// Lower bufferized dense contractions to BDLAME for the BDL-v1-mini.
/// This requires stack memory accessible to the matrix engine and exclusive
/// use of its state. Unsupported contractions remain available to later passes.
/// Float conversions require permission to reassociate the accumulation.
std::unique_ptr<Pass> createLowerLinalgToBDLAMEPass();
void registerLowerLinalgToBDLAMEPass();

} // namespace buddy
} // namespace mlir

#endif // BUDDY_CONVERSION_LOWERLINALGTOBDLAME_H
