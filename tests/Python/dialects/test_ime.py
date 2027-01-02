# RUN: %PYTHON %s | FileCheck %s

from buddy_mlir import ir
from buddy_mlir.dialects import func, ime
from buddy_mlir.passmanager import PassManager


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


def svec(n, element):
    return ir.VectorType.get([n], element, scalable=[True])


# The intrinsics of the A100 kernels: named operands, the result type given.
# CHECK-LABEL: TEST: testIntrinsics
@run
def testIntrinsics():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        i8 = ir.IntegerType.get_signless(8)
        v8i8, v4f16 = svec(8, i8), svec(4, ir.F16Type.get())
        v4f32 = svec(4, ir.F32Type.get())
        with ir.InsertionPoint(module.body):

            @func.FuncOp.from_py_func(v4f16, v8i8, v8i8, v4f16)
            def dot_hp(acc, a, b, scales):
                return ime.intr_vmadot_hp(
                    v4f16, vd=acc, vs1=a, vs2=b, scales=scales, group=3
                )

            @func.FuncOp.from_py_func(v4f32, v4f16, v4f16)
            def dot_f16(acc, a, b):
                return ime.intr_vfmadot(v4f32, vd=acc, vs1=a, vs2=b)

        module.operation.verify()
        # CHECK: func.func @dot_hp(%[[C:.*]]: vector<[4]xf16>, %[[A:.*]]: vector<[8]xi8>, %[[B:.*]]: vector<[8]xi8>, %[[S:.*]]: vector<[4]xf16>)
        # CHECK-NEXT: "ime.intr.vmadot.hp"(%[[C]], %[[A]], %[[B]], %[[S]]) <{group = 3 : i32}>
        # CHECK: func.func @dot_f16(%[[C:.*]]: vector<[4]xf32>, %[[A:.*]]: vector<[4]xf16>, %[[B:.*]]: vector<[4]xf16>)
        # CHECK-NEXT: "ime.intr.vfmadot"(%[[C]], %[[A]], %[[B]])
        print(module)

        # An op read back from the IR is an object of its class.
        op = module.body.operations[0].entry_block.operations[0]
        # CHECK: True 3 True
        print(
            isinstance(op, ime.Vmadot_HP_IntrOp),
            op.group.value,
            op.scales == op.operands[3],
        )


# CHECK-LABEL: TEST: testInvalidGroup
@run
def testInvalidGroup():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        i8 = ir.IntegerType.get_signless(8)
        v8i8, v4f16 = svec(8, i8), svec(4, ir.F16Type.get())
        with ir.InsertionPoint(module.body):

            @func.FuncOp.from_py_func(v4f16, v8i8, v8i8, v4f16)
            def dot_hp(acc, a, b, scales):
                return ime.intr_vmadot_hp(v4f16, acc, a, b, scales, group=8)

        try:
            module.operation.verify()
        except ir.MLIRError as e:
            # CHECK: attribute 'group' failed to satisfy constraint
            print(e.error_diagnostics[0].message)


# The ops on memrefs, and their lowering for the K3.
# CHECK-LABEL: TEST: testMemRefOps
@run
def testMemRefOps():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        f16, index = ir.F16Type.get(), ir.IndexType.get()
        with ir.InsertionPoint(module.body):

            @func.FuncOp.from_py_func(
                ir.MemRefType.get([8, 8], ir.F32Type.get()),
                ir.MemRefType.get([8, 8], f16),
                ir.MemRefType.get([8, 8], f16),
            )
            def tile(c, a, b):
                ime.vfwmadot(c, a, b)

            @func.FuncOp.from_py_func(
                ir.MemRefType.get([16, 32], f16),
                ir.MemRefType.get([256], f16),
                ir.MemRefType.get([512], f16),
                index,
            )
            def block(c, a, b, at):
                ime.gemm_f16(c, a, b, at, at, k=16, n=32, tile_m=16)

        module.operation.verify()
        # CHECK: ime.vfwmadot %{{.*}}, %{{.*}}, %{{.*}} : memref<8x8xf32>, memref<8x8xf16>, memref<8x8xf16>
        # CHECK: ime.gemm_f16 {{.*}}k = 16 : i64, n = 32 : i64, tile_m = 16 : i64
        print(module)

        pm = PassManager("builtin.module")
        pm.add("lower-ime{target=k3}")
        pm.run(module.operation)
        # CHECK: lowered:
        print("lowered:")
        # CHECK: func.func @tile
        # CHECK-NOT: ime.
        # CHECK: smt.vfwmadot
        # CHECK: func.func @block
        # CHECK-NOT: ime.
        # CHECK: smt.vfwmadot
        print(module)
