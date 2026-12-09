"""Exactness of the compiled CPU v2 step (loopcpu/cpu2.py) against the plain-Python reference, no model needed.

Random programs (every field of every slot random), random registers and RAM, random pc (incl. past the end) and
some halted states; the instruction at pc is made to meet the ISA preconditions on its state. One compiled step must
reproduce the reference's whole mutable state (pc, halt, steps, registers, RAM) exactly. Run on a small spec
(N=64, NR=8, NM=32) and on the shipped one (Spec2()).
    python tests/test_cpu2.py [N_CASES=20000] [SEED=0]
"""
import os, sys, random, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loopcpu"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import cpu2 as C
from micromachines.hdl import ReLUNet

N_CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
r = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
fail = 0
for sp, n in ((C.Spec2(N=64, NR=8, NM=32), N_CASES), (C.Spec2(), N_CASES // 4)):
    t0 = time.time(); comp = C.build_cpu2(sp); s = C.circuit_stats(comp)
    net = ReLUNet(comp).to(dev)
    print(f"{sp}: {s['units']} units, {s['nonzeros']} nonzeros, {s['layers']} layers, built in {time.time() - t0:.0f}s")
    cases = [C.random_case(sp, r) for _ in range(n)]
    ops = {}
    bad = 0
    for i0 in range(0, n, 512):
        chunk = cases[i0:i0 + 512]
        x = torch.tensor([C.encode(sp, rom, R, M, pc, h, st) for rom, R, M, pc, h, st in chunk], device=dev, dtype=torch.float32)
        y = net(x).cpu()
        for j, (rom, R, M, pc, h, st) in enumerate(chunk):
            o = "halted" if h else (rom[pc][0] if pc < len(rom) else "past-end")
            ops[o] = ops.get(o, 0) + 1
            want = C.ref_step(sp, rom, (pc, h, st, R, M))
            got = y[j].tolist()
            ok = all(float(v) == float(w) for v, w in zip(got, C.encode(sp, [], want[3], want[4], *want[:3])[:sp.MUT]))
            if not ok:
                bad += 1
                if bad <= 5:
                    g = [int(v) if v == int(v) else v for v in got]
                    print("  MISMATCH op", o, "ins", rom[pc] if pc < len(rom) else None, "pc", pc,
                          "want pc/halt/steps", want[:3], "got", g[:3])
                    dR = [(q, want[3][q], g[sp.reg(q)]) for q in range(sp.NR) if want[3][q] != g[sp.reg(q)]]
                    dM = [(m, want[4][m], g[sp.mem(m)]) for m in range(sp.NM) if want[4][m] != g[sp.mem(m)]]
                    print("    reg diffs", dR[:5], "mem diffs", dM[:5])
    print(f"  {n} random steps, {bad} mismatches; ops {dict(sorted(ops.items()))}")
    fail += bad
print("PASS" if fail == 0 else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
