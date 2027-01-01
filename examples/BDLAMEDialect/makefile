SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

BUDDY_OPT ?= ../../build/bin/buddy-opt
BUDDY_TRANSLATE ?= ../../build/bin/buddy-translate
BUDDY_LLC ?= ../../build/bin/buddy-llc

.PHONY: all clean help \
	bdlame-matmul-lower bdlame-matmul-translate \
	bdlame-matmul-asm bdlame-matmul-obj \
	linalg-to-bdlame-matmul-i8-lower \
	linalg-to-bdlame-matmul-i8-translate \
	linalg-to-bdlame-matmul-i8-asm linalg-to-bdlame-matmul-i8-obj \
	linalg-to-bdlame-matmul-f16-lower \
	linalg-to-bdlame-matmul-f16-translate \
	linalg-to-bdlame-matmul-f16-asm linalg-to-bdlame-matmul-f16-obj \
	linalg-to-bdlame-generic-i8-lower \
	linalg-to-bdlame-generic-i8-translate \
	linalg-to-bdlame-generic-i8-asm linalg-to-bdlame-generic-i8-obj \
	linalg-to-bdlame-generic-f16-lower \
	linalg-to-bdlame-generic-f16-translate \
	linalg-to-bdlame-generic-f16-asm linalg-to-bdlame-generic-f16-obj

all: bdlame-matmul-asm

//===----------------------------------------------------------------------===//
# bdlame-matmul (Ztt v0.7: configure + load + compute + store)
# Copy this four-target block when adding another example.
//===----------------------------------------------------------------------===//

bdlame-matmul-lower:
	@echo "=== Lowering BDLAME matrix multiplication ==="
	${BUDDY_OPT} matmul.mlir \
		--lower-bdlame \
		-o bdlame-matmul-lowered.mlir
	@echo "Lowered MLIR saved to bdlame-matmul-lowered.mlir"

bdlame-matmul-translate:
	@echo "=== Translating BDLAME matrix multiplication to LLVM IR ==="
	@${BUDDY_OPT} matmul.mlir \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir \
		-o bdlame-matmul.ll
	@echo "Output saved to bdlame-matmul.ll"

bdlame-matmul-asm:
	@echo "=== Generating XBDLAME assembly ==="
	@${BUDDY_OPT} matmul.mlir \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=asm -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o bdlame-matmul.s
	@echo "Output saved to bdlame-matmul.s"

bdlame-matmul-obj:
	@echo "=== Generating a RISC-V XBDLAME object ==="
	@${BUDDY_OPT} matmul.mlir \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=obj -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o bdlame-matmul.o
	@echo "Output saved to bdlame-matmul.o"

//===----------------------------------------------------------------------===//
# linalg-to-bdlame-matmul-i8 (linalg.matmul, INT8 to INT32)
//===----------------------------------------------------------------------===//

linalg-to-bdlame-matmul-i8-lower:
	${BUDDY_OPT} linalg-to-bdlame-matmul-i8.mlir \
		--lower-linalg-to-bdlame \
		-o linalg-to-bdlame-matmul-i8-lowered.mlir

linalg-to-bdlame-matmul-i8-translate:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir -o linalg-to-bdlame-matmul-i8.ll

linalg-to-bdlame-matmul-i8-asm:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=asm -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o linalg-to-bdlame-matmul-i8.s

linalg-to-bdlame-matmul-i8-obj:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=obj -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o linalg-to-bdlame-matmul-i8.o

//===----------------------------------------------------------------------===//
# linalg-to-bdlame-matmul-f16 (linalg.matmul, FP16 to FP32)
//===----------------------------------------------------------------------===//

linalg-to-bdlame-matmul-f16-lower:
	${BUDDY_OPT} linalg-to-bdlame-matmul-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		-o linalg-to-bdlame-matmul-f16-lowered.mlir

linalg-to-bdlame-matmul-f16-translate:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir -o linalg-to-bdlame-matmul-f16.ll

linalg-to-bdlame-matmul-f16-asm:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=asm -mtriple=riscv64 \
		-mattr=+m,+f,+xbdlame -target-abi=lp64 -verify-machineinstrs \
		-o linalg-to-bdlame-matmul-f16.s

linalg-to-bdlame-matmul-f16-obj:
	@${BUDDY_OPT} linalg-to-bdlame-matmul-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=obj -mtriple=riscv64 \
		-mattr=+m,+f,+xbdlame -target-abi=lp64 -verify-machineinstrs \
		-o linalg-to-bdlame-matmul-f16.o

//===----------------------------------------------------------------------===//
# linalg-to-bdlame-generic-i8 (linalg.generic, INT8 to INT32)
//===----------------------------------------------------------------------===//

linalg-to-bdlame-generic-i8-lower:
	${BUDDY_OPT} linalg-to-bdlame-generic-i8.mlir \
		--lower-linalg-to-bdlame \
		-o linalg-to-bdlame-generic-i8-lowered.mlir

linalg-to-bdlame-generic-i8-translate:
	@${BUDDY_OPT} linalg-to-bdlame-generic-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir -o linalg-to-bdlame-generic-i8.ll

linalg-to-bdlame-generic-i8-asm:
	@${BUDDY_OPT} linalg-to-bdlame-generic-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=asm -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o linalg-to-bdlame-generic-i8.s

linalg-to-bdlame-generic-i8-obj:
	@${BUDDY_OPT} linalg-to-bdlame-generic-i8.mlir \
		--lower-linalg-to-bdlame \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=obj -mtriple=riscv64 \
		-mattr=+m,+xbdlame -verify-machineinstrs \
		-o linalg-to-bdlame-generic-i8.o

//===----------------------------------------------------------------------===//
# linalg-to-bdlame-generic-f16 (linalg.generic, FP16 to FP32)
//===----------------------------------------------------------------------===//

linalg-to-bdlame-generic-f16-lower:
	${BUDDY_OPT} linalg-to-bdlame-generic-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		-o linalg-to-bdlame-generic-f16-lowered.mlir

linalg-to-bdlame-generic-f16-translate:
	@${BUDDY_OPT} linalg-to-bdlame-generic-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir -o linalg-to-bdlame-generic-f16.ll

linalg-to-bdlame-generic-f16-asm:
	@${BUDDY_OPT} linalg-to-bdlame-generic-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=asm -mtriple=riscv64 \
		-mattr=+m,+f,+xbdlame -target-abi=lp64 -verify-machineinstrs \
		-o linalg-to-bdlame-generic-f16.s

linalg-to-bdlame-generic-f16-obj:
	@${BUDDY_OPT} linalg-to-bdlame-generic-f16.mlir \
		--lower-linalg-to-bdlame='allow-fp-reassoc=true' \
		--lower-bdlame \
		--convert-linalg-to-loops \
		--lower-affine \
		--convert-scf-to-cf \
		--expand-strided-metadata \
		--lower-affine \
		--convert-cf-to-llvm \
		--convert-arith-to-llvm \
		--convert-math-to-llvm \
		--convert-func-to-llvm \
		--finalize-memref-to-llvm \
		--reconcile-unrealized-casts | \
	${BUDDY_TRANSLATE} --buddy-to-llvmir | \
	${BUDDY_LLC} -filetype=obj -mtriple=riscv64 \
		-mattr=+m,+f,+xbdlame -target-abi=lp64 -verify-machineinstrs \
		-o linalg-to-bdlame-generic-f16.o

help:
	@echo "bdlame-matmul-lower     " \
		"Lower BDLAME operations to intrinsic calls"
	@echo "bdlame-matmul-translate  Compile matmul.mlir to LLVM IR (.ll)"
	@echo "bdlame-matmul-asm       " \
		"Compile matmul.mlir to XBDLAME assembly (.s; default)"
	@echo "bdlame-matmul-obj       " \
		"Compile matmul.mlir to a RISC-V object (.o)"
	@echo "linalg-to-bdlame-matmul-i8-{lower,translate,asm,obj}"
	@echo "linalg-to-bdlame-matmul-f16-{lower,translate,asm,obj}"
	@echo "linalg-to-bdlame-generic-i8-{lower,translate,asm,obj}"
	@echo "linalg-to-bdlame-generic-f16-{lower,translate,asm,obj}"
	@echo "clean                   Remove generated files"

clean:
	$(RM) bdlame-matmul-lowered.mlir bdlame-matmul.ll \
		bdlame-matmul.s bdlame-matmul.o
	$(RM) linalg-to-bdlame-matmul-i8-lowered.mlir \
		linalg-to-bdlame-matmul-i8.ll linalg-to-bdlame-matmul-i8.s \
		linalg-to-bdlame-matmul-i8.o
	$(RM) linalg-to-bdlame-matmul-f16-lowered.mlir \
		linalg-to-bdlame-matmul-f16.ll linalg-to-bdlame-matmul-f16.s \
		linalg-to-bdlame-matmul-f16.o
	$(RM) linalg-to-bdlame-generic-i8-lowered.mlir \
		linalg-to-bdlame-generic-i8.ll linalg-to-bdlame-generic-i8.s \
		linalg-to-bdlame-generic-i8.o
	$(RM) linalg-to-bdlame-generic-f16-lowered.mlir \
		linalg-to-bdlame-generic-f16.ll linalg-to-bdlame-generic-f16.s \
		linalg-to-bdlame-generic-f16.o
