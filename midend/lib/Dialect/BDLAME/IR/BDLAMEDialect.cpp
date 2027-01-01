//===- BDLAMEDialect.cpp - BDLAME dialect implementation ------------------===//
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

#include "Dialect/BDLAME/BDLAMEDialect.h"
#include "Dialect/BDLAME/BDLAMEOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace buddy::bdlame;

#include "BDLAME/BDLAMEDialect.cpp.inc"

#define GET_OP_CLASSES
#include "BDLAME/BDLAME.cpp.inc"

void BDLAMEDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "BDLAME/BDLAME.cpp.inc"
      >();
}
