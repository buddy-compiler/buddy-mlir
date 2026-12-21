# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# Opt-in f16 KV cache support in frontend/Python/graph/transform/k3_w4.py
# (kv_dtype="f16"), halving KV memory footprint and long-context bandwidth.

from buddy.compiler.graph.transform import k3_w4

for m, ime in [(1, False), (32, False), (64, True)]:
    spec_f32 = {
        "kind": "attn",
        "name": f"k3_attn_m{m}_f32",
        "m": m,
        "heads": 4,
        "kv_heads": 2,
        "dim": 128,
        "ctx": 128,
        "scale": 128**-0.5,
        "threads": 4,
        "ime": ime,
    }
    spec_f16 = dict(spec_f32, name=f"k3_attn_m{m}_f16", kv_dtype="f16")
    ir_f32 = k3_w4.gen_kernels([spec_f32], emulate_ime=ime)
    # Existing callers omit kv_dtype. Explicit f32 must preserve their IR.
    assert ir_f32 == k3_w4.gen_kernels(
        [dict(spec_f32, kv_dtype="f32")], emulate_ime=ime
    )
    ir_f16 = k3_w4.gen_kernels([spec_f16], emulate_ime=ime)
    assert "memref<1x2x128x128xf32>" in ir_f32
    assert "memref<1x2x128x128xf16>" in ir_f16
    assert "arith.truncf" in ir_f16
    if not ime:
        assert "arith.extf" in ir_f16
    else:
        # Prefill IME reads f16 KV directly without extra f32->f16 truncation
        # inside the K/V pack loop (only the initial K/V store truncates).
        assert ir_f16.count("arith.truncf") == ir_f32.count("arith.truncf") - 12
    print(f"kv_f16 m={m} ime={ime}: ok")
# CHECK: kv_f16 m=1 ime=False: ok
# CHECK: kv_f16 m=32 ime=False: ok
# CHECK: kv_f16 m=64 ime=True: ok
