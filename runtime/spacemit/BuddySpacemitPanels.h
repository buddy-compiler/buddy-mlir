//===- BuddySpacemitPanels.h - K3 scratch panel ABI -----------------------===//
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
#ifndef BUDDY_SPACEMIT_PANELS_H
#define BUDDY_SPACEMIT_PANELS_H
#include <stdint.h>

// Ranked memref<?xi8> descriptor returned by an external MLIR C wrapper.
typedef struct {
  char *allocated, *aligned;
  int64_t offset, size, stride;
} ByteBuffer;

void _mlir_ciface_buddy_spacemit_acquire_panels(ByteBuffer *, int64_t, int64_t);
void _mlir_ciface_buddy_spacemit_release_panels(ByteBuffer *);
#endif
