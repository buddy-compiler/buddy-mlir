// SPDX-License-Identifier: Apache-2.0
#include <cblas.h>
#include <limits.h>
#include <stdint.h>

typedef struct {
  float *allocated;
  float *aligned;
  intptr_t offset;
  intptr_t sizes[2];
  intptr_t strides[2];
} F32Matrix;

static int isRowMajor(const F32Matrix *a) {
  return a->strides[1] == 1 && a->strides[0] >= a->sizes[1] &&
         a->strides[0] <= INT_MAX;
}

// Subgraph arguments can have dynamic strides even for contiguous weights.
// linalg.matmul accumulates into its destination, hence beta = 1.
void _mlir_ciface_buddy_cblas_sgemm(F32Matrix *a, F32Matrix *b, F32Matrix *c) {
  if (!isRowMajor(a) || !isRowMajor(b) || !isRowMajor(c)) {
    for (intptr_t i = 0; i < c->sizes[0]; ++i)
      for (intptr_t j = 0; j < c->sizes[1]; ++j) {
        float *out =
            c->aligned + c->offset + i * c->strides[0] + j * c->strides[1];
        for (intptr_t k = 0; k < a->sizes[1]; ++k)
          *out +=
              a->aligned[a->offset + i * a->strides[0] + k * a->strides[1]] *
              b->aligned[b->offset + k * b->strides[0] + j * b->strides[1]];
      }
    return;
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, a->sizes[0],
              b->sizes[1], a->sizes[1], 1.0f, a->aligned + a->offset,
              a->strides[0], b->aligned + b->offset, b->strides[0], 1.0f,
              c->aligned + c->offset, c->strides[0]);
}

typedef struct {
  float *allocated;
  float *aligned;
  intptr_t offset;
  intptr_t sizes[3];
  intptr_t strides[3];
} F32Batch;

static F32Matrix slice(F32Batch *x, intptr_t i) {
  F32Matrix m = {x->allocated,
                 x->aligned,
                 x->offset + i * x->strides[0],
                 {x->sizes[1], x->sizes[2]},
                 {x->strides[1], x->strides[2]}};
  return m;
}

void _mlir_ciface_buddy_cblas_batch_sgemm(F32Batch *a, F32Batch *b,
                                          F32Batch *c) {
  for (intptr_t i = 0; i < c->sizes[0]; ++i) {
    F32Matrix lhs = slice(a, i), rhs = slice(b, i), out = slice(c, i);
    _mlir_ciface_buddy_cblas_sgemm(&lhs, &rhs, &out);
  }
}
