SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

BUDDY_OPT ?= ../../build/bin/buddy-opt
BUDDY_TRANSLATE ?= ../../build/bin/buddy-translate
BUDDY_LLC ?= ../../build/bin/buddy-llc

.PHONY: all clean help \
	bdlame-matmul-lower bdlame-matmul-translate \
	bdlame-matmul-asm bdlame-matmul-obj

all: bdlame-matmul-asm

#===----------------------------------------------------------------------===#
# bdlame-matmul (Ztt v0.7: configure + load + compute + store)
# Copy this four-target block when adding another example.
#===----------------------------------------------------------------------===#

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

help:
	@echo "bdlame-matmul-lower     " \
		"Lower BDLAME operations to intrinsic calls"
	@echo "bdlame-matmul-translate  Compile matmul.mlir to LLVM IR (.ll)"
	@echo "bdlame-matmul-asm       " \
		"Compile matmul.mlir to XBDLAME assembly (.s; default)"
	@echo "bdlame-matmul-obj       " \
		"Compile matmul.mlir to a RISC-V object (.o)"
	@echo "clean                   Remove generated files"

clean:
	$(RM) bdlame-matmul-lowered.mlir bdlame-matmul.ll \
		bdlame-matmul.s bdlame-matmul.o
