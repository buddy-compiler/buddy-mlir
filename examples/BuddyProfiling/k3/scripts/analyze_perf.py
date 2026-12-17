#!/usr/bin/env python3
"""Offline analysis of the buddy-cli perf samples (runs locally or on the board; stdlib only).

  analyze_perf.py --script script_dwarf.txt.gz [--ipc script_ipc.txt.gz] [--tp tp_profile.txt --nm model_so.nm]
                  [--folded-prefix out/flame]  > analysis.md

* --script: `perf script -F comm,tid,time,event,period,ip,sym,dso` output of a call-graph recording
  (dwarf or fp). Each sample's leaf symbol is classified:
    kernel compute  X..omp_par / X__tile / X (Buddy codegen kernels, k3_*), plus the IME helper functions
                    (k3_attn_ime_*, k3_ime_hp_step) attributed to their calling kernel when the call chain has it
    pool barrier    __kmpc_barrier (spin), attributed to the region (X..omp_par) that called it
    pool join       __kmpc_fork_call (thread 0 spinning until the workers finish the region)
    pool idle       worker (pool thread spinning for the next region; this is where the 7 workers sit
                    while thread 0 runs serial code between regions)
    serial glue     forward_prefill / forward_decode and anything else in the model .so
    other           libc, buddy-cli, runner .so (sampler, tokenizer), ...
  Samples are weighted by their period (cycles), as perf report does (-F <freq> makes periods vary).
  The call chains of this perf build are not usable on riscv64 beyond the caller of a leaf function
  (frame pointers absent in the generated code, DWARF unwinding fails). A leaf helper (k3_ime_hp_step,
  k3_attn_ime_*, expf ...) is attributed to the kernel found in its 2nd frame (= ra register); the
  remaining barrier / join / idle samples (and helpers without a kernel caller) are attributed by
  TIME: all pool threads run the same parallel region, so such a sample belongs to the kernel of the
  nearest-in-time kernel sample of any thread (within --window ms); otherwise it stays unattributed.
  The prefill/decode split is by time: decode starts at the first sample of a decode (m1) kernel.
* --ipc: leader-sampled {cycles,instructions} script -> IPC per symbol.
* --tp/--nm: BUDDY_THREAD_POOL_PROFILE=1 stderr and `nm -n` of the model .so -> per-kernel wall time,
  joined with the perf shares.
"""

import argparse
import gzip
import re
from collections import Counter, defaultdict

HDR = re.compile(r"^\s*(\S+)\s+(\d+)\s+([\d.]+):\s+(\d+)\s+(\S+?):?\s*$")
HDR1 = re.compile(
    r"^\s*(?:(\S+)\s+)?(\d+)\s+([\d.]+):\s+(\d+)\s+(\S+?):\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$"
)
FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$")


def opn(p):
    return (
        gzip.open(p, "rt", errors="replace")
        if p.endswith(".gz")
        else open(p, errors="replace")
    )


def read_callchain_script(path):
    """yield (tid, time, period, event, [(sym, dso), ...leaf first])"""
    cur = None
    for line in opn(path):
        if not line.strip():
            if cur:
                yield cur
            cur = None
            continue
        m = FRAME.match(line)
        if m and cur is not None:
            cur[4].append((m.group(2), m.group(3)))
            continue
        m = HDR.match(line)
        if m:
            if cur:
                yield cur
            cur = (
                int(m.group(2)),
                float(m.group(3)),
                int(m.group(4)),
                m.group(5),
                [],
            )
            continue
        m = HDR1.match(line)  # no call chain: everything on one line
        if m:
            if cur:
                yield cur
            yield (
                int(m.group(2)),
                float(m.group(3)),
                int(m.group(4)),
                m.group(5),
                [(m.group(7), m.group(8))],
            )
            cur = None
    if cur:
        yield cur


def base_dso(d):
    return d.rsplit("/", 1)[-1]


def kernel_name(sym):
    sym = re.sub(r"\.\d+$", "", sym)  # X..omp_par.5 -> X..omp_par
    for suf in ("..omp_par", "__tile"):
        if sym.endswith(suf):
            sym = sym[: -len(suf)]
    return sym


IME_HELPERS = ("k3_attn_ime_qk", "k3_attn_ime_pv", "k3_ime_hp_step")
POOL = {
    "__kmpc_barrier": "pool barrier",
    "__kmpc_fork_call": "pool join",
    "worker": "pool idle",
    "invoke": "pool other",
    "__kmpc_for_static_init_8u": "pool other",
    "__kmpc_for_static_fini": "pool other",
    "__kmpc_global_thread_num": "pool other",
    "__kmpc_push_num_threads": "pool other",
}


def is_kernel(sym):
    return sym.startswith("k3_") or sym.startswith("subgraph")


def classify(chain):
    """-> (category, kernel or '' (to be attributed by time))"""
    sym, dso = chain[0]
    model = "model.so" in base_dso(dso) or base_dso(dso).endswith("_model.so")
    # The 2nd frame comes from the ra register (the riscv user unwinder takes the caller from ra, then
    # follows the frame-pointer chain). For a leaf function (IME helpers, expf, ...) ra is its caller,
    # so that one frame is trustworthy; deeper frames are not (no frame pointers in the generated code).
    ra = chain[1][0] if len(chain) > 1 else ""
    ra_kernel = (
        kernel_name(ra)
        if is_kernel(ra) and not ra.startswith(IME_HELPERS)
        else ""
    )
    if model and sym in POOL:
        return POOL[sym], ""
    if model and sym.startswith(IME_HELPERS):
        return "kernel compute", ra_kernel
    if model and is_kernel(sym):
        return "kernel compute", kernel_name(sym)
    if ra_kernel:  # e.g. expf / sincosf called from a kernel
        return "kernel compute", ra_kernel
    if model:
        return "serial glue", sym
    if sym == "[unknown]":
        return "other", f"[unknown] ({base_dso(dso)})"
    return "other", f"{sym} ({base_dso(dso)})"


def phase_of_kernel(k):
    if not k:
        return ""
    if "prefill" in k or "_m64_" in k:
        return "prefill"
    if "_m1_" in k:
        return "decode"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--ipc")
    ap.add_argument("--tp")
    ap.add_argument("--nm")
    ap.add_argument("--folded-prefix")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument(
        "--window",
        type=float,
        default=1.0,
        help="ms, temporal attribution window",
    )
    a = ap.parse_args()

    samples = list(read_callchain_script(a.script))
    nsamp = len(samples)
    n = sum(s[2] for s in samples)  # total weight (event count)
    tmin = min(s[1] for s in samples)
    tmax = max(s[1] for s in samples)
    leaf_sym = Counter()
    leaf_dso = Counter()
    cls = []
    for tid, t, per, ev, ch in samples:
        if not ch:
            ch = [("[none]", "[none]")]
        c, k = classify(ch)
        cls.append([t, tid, c, k, ch, per, k])
        leaf_sym[(ch[0][0], base_dso(ch[0][1]))] += per
        leaf_dso[base_dso(ch[0][1])] += per
    # temporal attribution of the samples without a named kernel (pool waits, IME helpers)
    import bisect

    kt = sorted((x[0], x[3]) for x in cls if x[2] == "kernel compute" and x[3])
    ktimes = [x[0] for x in kt]
    W = a.window / 1000.0
    for x in cls:
        if x[3] == "" and (x[2].startswith("pool") or x[2] == "kernel compute"):
            i = bisect.bisect_left(ktimes, x[0])
            best = None
            for j in (i - 1, i):
                if (
                    0 <= j < len(kt)
                    and abs(kt[j][0] - x[0]) <= W
                    and (
                        best is None
                        or abs(kt[j][0] - x[0]) < abs(best[0] - x[0])
                    )
                ):
                    best = kt[j]
            x[6] = best[1] if best else ""
    cls = [tuple(x) for x in cls]
    # phase boundary: first decode-kernel compute sample
    dec_t = min(
        (
            x[0]
            for x in cls
            if x[2] == "kernel compute" and phase_of_kernel(x[3]) == "decode"
        ),
        default=tmax,
    )
    depth = Counter(min(len(x[4]), 12) for x in cls)
    print(f"## perf samples: {a.script}\n")
    print(
        f"{nsamp} samples (weight = period, total {n:.4g}), {len({s[0] for s in samples})} threads, span {tmax - tmin:.3f} s; "
        f"decode starts {dec_t - tmin:.3f} s after the first sample (first m1-kernel sample)\n"
    )
    print(
        "call-chain depth histogram (frames incl. leaf, 12 = 12+): "
        + ", ".join(f"{d}:{depth[d]}" for d in sorted(depth))
        + "\n"
    )

    print("### Top leaf symbols (all threads, inference window)\n")
    print("| # | share | symbol | dso |\n|---|---|---|---|")
    for i, ((s, d), c) in enumerate(leaf_sym.most_common(a.top), 1):
        print(f"| {i} | {100 * c / n:.1f}% | `{s}` | {d} |")
    print("\n### Share by DSO\n")
    print("| dso | share |\n|---|---|")
    for d, c in leaf_dso.most_common(10):
        print(f"| {d} | {100 * c / n:.2f}% |")

    # categories per phase
    print("\n### Categories per phase (share of the phase's samples)\n")

    def ph(t):
        return "prefill" if t < dec_t else "decode"

    catc = defaultdict(Counter)
    tot = Counter()
    for t, tid, c, k, ch, per, ka in cls:
        catc[ph(t)][c] += per
        tot[ph(t)] += per
        catc["all"][c] += per
        tot["all"] += per
    cats = [
        "kernel compute",
        "pool barrier",
        "pool join",
        "pool idle",
        "pool other",
        "serial glue",
        "other",
    ]
    print("| category | prefill | decode | all |\n|---|---|---|---|")
    for c in cats:
        print(
            f"| {c} | "
            + " | ".join(
                f"{100 * catc[p][c] / max(tot[p], 1):.1f}%"
                for p in ("prefill", "decode", "all")
            )
            + " |"
        )
    print(
        f"| total weight | {tot['prefill']:.4g} | {tot['decode']:.4g} | {tot['all']:.4g} |"
    )

    # per kernel: compute + attributed barrier/join samples
    kc = defaultdict(Counter)
    unattributed = Counter()
    for t, tid, c, k, ch, per, ka in cls:
        if c in (
            "kernel compute",
            "pool barrier",
            "pool join",
            "pool idle",
            "pool other",
        ):
            key = "compute" if c == "kernel compute" else c
            if ka:
                kc[ka][key] += per
            else:
                unattributed[c] += per
    print(
        f"\n### Per kernel (perf): kernel samples + pool spin samples attributed by time (window {a.window} ms)\n"
    )
    print(
        "unattributed share: "
        + ", ".join(f"{c} {100 * v / n:.2f}%" for c, v in unattributed.items())
        + "\n"
    )
    print(
        "| kernel | phase | compute | barrier spin | join spin | idle/tail spin | share of all | spin share |\n|---|---|---|---|---|---|---|---|"
    )
    perf_k = {}
    for k, v in sorted(kc.items(), key=lambda kv: -sum(kv[1].values())):
        totk = sum(v.values())
        perf_k[k] = (totk, v)

        def f(x):
            return f"{100 * x / n:.2f}%"

        print(
            f"| `{k}` | {phase_of_kernel(k)} | {f(v['compute'])} | {f(v['pool barrier'])} | {f(v['pool join'])} | "
            f"{f(v['pool idle'] + v['pool other'])} | {100 * totk / n:.1f}% | {100 * (totk - v['compute']) / totk:.0f}% |"
        )

    # per thread
    thr = defaultdict(Counter)
    for t, tid, c, k, ch, per, ka in cls:
        thr[tid][c] += per
    print("\n### Per thread\n")
    print(
        "| tid | share of all | "
        + " | ".join(cats)
        + " |\n|---|---|"
        + "---|" * len(cats)
    )
    for tid in sorted(thr):
        s = sum(thr[tid].values())
        print(
            f"| {tid} | {100 * s / n:.1f}% | "
            + " | ".join(f"{100 * thr[tid][c] / s:.0f}%" for c in cats)
            + " |"
        )

    if a.folded_prefix:
        for p in ("prefill", "decode"):
            f = defaultdict(int)
            for t, tid, c, k, ch, per, ka in cls:
                if ph(t) == p:
                    # FlameGraph stack: phase;kernel(by time);leaf ...  (call chains are unreliable here)
                    stack = [p, ka or k or "(no kernel)"] + [
                        s.replace(";", ":") for s, d in reversed(ch[:1])
                    ]
                    f[";".join(stack)] += per
            with open(f"{a.folded_prefix}_{p}.folded", "w") as o:
                for st, c in sorted(f.items()):
                    o.write(f"{st} {c}\n")

    if a.ipc:
        cyc = Counter()
        ins = Counter()
        ptime = []
        for tid, t, per, ev, ch in read_callchain_script(a.ipc):
            s = ch[0][0] if ch else "[none]"
            if ev.startswith("cycles"):
                cyc[s] += per
            elif ev.startswith("instructions"):
                ins[s] += per
        C = sum(cyc.values())
        I = sum(ins.values())
        print(
            f"\n### IPC per symbol (leader sampling {{cycles,instructions}}:S), overall IPC {I / C:.3f}\n"
        )
        print(
            "| symbol | cycles share | instructions share | IPC |\n|---|---|---|---|"
        )
        for s, c in cyc.most_common(a.top):
            print(
                f"| `{s}` | {100 * c / C:.1f}% | {100 * ins[s] / I:.1f}% | {ins[s] / c:.3f} |"
            )

    if a.tp and a.nm:
        syms = []
        with open(a.nm) as fh:
            for line in fh:
                p = line.split()
                if len(p) >= 3:
                    syms.append((int(p[0], 16), p[2]))
        syms.sort()
        addr2sym = {ad: s for ad, s in syms}
        rows = []
        with open(a.tp, errors="replace") as fh:
            for line in fh:
                m = re.match(
                    r"\[BuddyThreadPool\] (\S+)\+0x([0-9a-f]+) (\d+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) (\d+)",
                    line,
                )
                if m:
                    off = int(m.group(2), 16)
                    sym = addr2sym.get(off)
                    if sym is None:  # enclosing symbol
                        sym = (
                            max(
                                ((ad, s) for ad, s in syms if ad <= off),
                                default=(0, "?"),
                            )[1]
                            + f"+{off:#x}"
                        )
                    rows.append(
                        (
                            kernel_name(sym),
                            sym,
                            int(m.group(3)),
                            float(m.group(4)),
                            float(m.group(5)),
                            float(m.group(7)),
                        )
                    )
        with open(a.tp, errors="replace") as fh:
            head = [l for l in fh if "profile:" in l]
        agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0, set()])
        for k, sym, calls, wall, gap, bar in rows:
            g = agg[k]
            g[0] += calls
            g[1] += wall
            g[2] += gap
            g[3] += bar
            g[4].add(sym)
        W = sum(g[1] for g in agg.values())
        print(
            "\n### Thread-pool profile (BUDDY_THREAD_POOL_PROFILE=1) joined with perf\n"
        )
        if head:
            print("`" + head[0].strip() + "`\n")
        print(
            "| kernel | region symbol(s) | calls | TP wall ms | TP share of region time | TP barrier thread-ms | barrier / (8 x wall) | perf share (kernel + attributed spin) | perf barrier+join / idle-tail spin |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for k, g in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            if g[1] < 0.005 * W:
                continue
            pk = perf_k.get(k)
            ps = f"{100 * pk[0] / n:.1f}%" if pk else "-"
            pw = (
                f"{100 * (pk[1]['pool barrier'] + pk[1]['pool join']) / pk[0]:.0f}% / {100 * (pk[1]['pool idle'] + pk[1]['pool other']) / pk[0]:.0f}%"
                if pk
                else "-"
            )
            ss = ", ".join(sorted(s for s in g[4]))[:80]
            print(
                f"| `{k}` | `{ss}` | {g[0]} | {g[1]:.1f} | {100 * g[1] / W:.1f}% | {g[3]:.1f} | {100 * g[3] / (8 * g[1]):.0f}% | {ps} | {pw} |"
            )
        small = sum(g[1] for g in agg.values() if g[1] < 0.005 * W)
        print(
            f"\n(regions below 0.5% of region time not listed: {small:.1f} ms total; TP region total {W:.1f} ms)"
        )


if __name__ == "__main__":
    main()
