# ===- a100_mma.py - Shared A100 FP16 matrix tile -------------------------===//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//

"""Emit a packed FP16 matrix tile for the SpacemiT A100."""

from buddy_mlir import ir
from buddy_mlir.dialects import arith, func, llvm, math, scf, vector


def emit_fp16_mma_8x64(name: str, *, emulate: bool = False):
    """Emit a private function at the current MLIR insertion point.

    The five i64 arguments are the A, B and output pointers, the number of
    K steps, and the byte stride between B steps. Per step, A is packed as
    [8 rows, 8 K] and B as [8 column blocks, 8 columns, 8 K]. The F32 output
    is stored as [8 column blocks, 8 rows, 8 columns]. ``emulate`` emits the
    same dot products with scalar F32 FMA for host tests.
    """
    index = ir.IndexType.get()
    i8 = ir.IntegerType.get_signless(8)
    i64 = ir.IntegerType.get_signless(64)
    f16, f32 = ir.F16Type.get(), ir.F32Type.get()
    ptr = ir.Type.parse("!llvm.ptr")
    fn = func.FuncOp(
        name, ir.FunctionType.get([i64] * 5, []), visibility="private"
    )
    entry = fn.add_entry_block()
    ap, bp, outp, steps, bstride = entry.arguments

    def gep(base, offset):
        return llvm.GEPOp(ptr, base, [offset], [-(2**31)], i8, 0).result

    def addi(a, b):
        return arith.AddIOp(a, b).result

    def muli(a, b):
        return arith.MulIOp(a, b).result

    with ir.InsertionPoint(entry):
        c0, c1, c8 = (arith.ConstantOp(index, i).result for i in (0, 1, 8))
        if emulate:
            zero = arith.ConstantOp(f32, 0.0).result
            c64i, c8i, c2i, c4i = (
                arith.ConstantOp(i64, i).result for i in (64, 8, 2, 4)
            )
        else:
            v4h = ir.VectorType.get([4], f16, scalable=[True])
            v4f = ir.VectorType.get([4], f32, scalable=[True])
            v32h = ir.VectorType.get([32], f16, scalable=[True])
            zero = arith.ConstantOp(
                v4f,
                ir.DenseElementsAttr.get_splat(v4f, ir.FloatAttr.get(f32, 0.0)),
            ).result
            a_stride = arith.ConstantOp(i64, 128).result
            out_offsets = [
                arith.ConstantOp(i64, 256 * j).result for j in range(8)
            ]
        a = llvm.IntToPtrOp(ptr, ap).result
        b = llvm.IntToPtrOp(ptr, bp).result
        out = llvm.IntToPtrOp(ptr, outp).result
        n = arith.IndexCastOp(index, steps).result
        if emulate:

            def f16_at(base, offset):
                value = llvm.LoadOp(
                    f16, gep(base, muli(offset, c2i)), alignment=2
                )
                return arith.ExtFOp(f32, value.result).result

            def i64_of(value):
                return arith.IndexCastOp(i64, value).result

            jl = scf.ForOp(c0, c8, c1)
            with ir.InsertionPoint(jl.body):
                j = i64_of(jl.induction_variable)
                rl = scf.ForOp(c0, c8, c1)
                with ir.InsertionPoint(rl.body):
                    r = i64_of(rl.induction_variable)
                    cl = scf.ForOp(c0, c8, c1)
                    with ir.InsertionPoint(cl.body):
                        c = i64_of(cl.induction_variable)
                        sl = scf.ForOp(c0, n, c1, [zero])
                        with ir.InsertionPoint(sl.body):
                            st = i64_of(sl.induction_variable)
                            bs = gep(b, muli(st, bstride))
                            kl = scf.ForOp(c0, c8, c1, [sl.inner_iter_args[0]])
                            with ir.InsertionPoint(kl.body):
                                k = i64_of(kl.induction_variable)
                                ai = addi(muli(st, c64i), addi(muli(r, c8i), k))
                                bi = addi(muli(j, c64i), addi(muli(c, c8i), k))
                                acc = math.FmaOp(
                                    f16_at(a, ai),
                                    f16_at(bs, bi),
                                    kl.inner_iter_args[0],
                                ).result
                                scf.YieldOp([acc])
                            scf.YieldOp([kl.results[0]])
                        at = addi(muli(j, c64i), addi(muli(r, c8i), c))
                        llvm.StoreOp(
                            sl.results[0], gep(out, muli(at, c4i)), alignment=4
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
        else:
            sl = scf.ForOp(c0, n, c1, [zero] * 8)
            with ir.InsertionPoint(sl.body):
                st = arith.IndexCastOp(i64, sl.induction_variable).result
                av = llvm.LoadOp(
                    v4h, gep(a, muli(st, a_stride)), alignment=2
                ).result
                bv = llvm.LoadOp(
                    v32h, gep(b, muli(st, bstride)), alignment=2
                ).result
                accs = []
                for j, acc in enumerate(sl.inner_iter_args):
                    bj = vector.ScalableExtractOp(v4h, bv, 4 * j).result
                    accs.append(
                        ir.Operation.create(
                            "ime.intr.vfmadot",
                            results=[v4f],
                            operands=[acc, av, bj],
                        ).result
                    )
                scf.YieldOp(accs)
            for acc, offset in zip(sl.results, out_offsets):
                llvm.StoreOp(acc, gep(out, offset), alignment=4)
        func.ReturnOp([])
