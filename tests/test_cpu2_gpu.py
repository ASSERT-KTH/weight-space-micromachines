"""The GPU CPU bank (loopcpu/cpu2_gpu.py) against the reference interpreter, on the calc_s4 drop-in program and its
reference streams (loopcpu/out/calc, made by loopcpu/calc_ref_streams.py): run_seq (whole streams) and step (token by
token, all rows at once) must give the recorded calc_s4 e at every position (the program equals it: check_calc.py).
Also times both, and the circuit backend on a few streams.
    python tests/test_cpu2_gpu.py [N_CIRCUIT=4]
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(HERE, "..", "loopcpu")
sys.path.insert(0, L); sys.path.insert(0, os.path.join(L, "progs")); sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import minic, cpu2_gpu as G
from check_calc import code_table

n_circ = int(sys.argv[1]) if len(sys.argv) > 1 else 4
d = os.path.join(L, "out", "calc"); codes = code_table(d)
prog = minic.compile_file(os.path.join(L, "progs", "calc_s4.py"))
fail = 0
for name in ("gsm", "synth"):
    rows = [json.loads(l) for l in open(os.path.join(d, f"streams_{name}.jsonl"))]
    T = max(len(r["ids"]) for r in rows); n = len(rows)
    cod = torch.zeros(n, T, dtype=torch.int32); want = torch.zeros(n, T, dtype=torch.int32); mask = torch.zeros(n, T, dtype=torch.bool)
    for i, r in enumerate(rows):
        cod[i, :len(r["ids"])] = torch.tensor([codes.get(t, 0) for t in r["ids"]]); want[i, :len(r["e"])] = torch.tensor(r["e"])
        mask[i, :len(r["ids"])] = True
    cod, want, mask = cod.cuda(), want.cuda(), mask.cuda()
    bank = G.CPUBank(prog, n)
    rws = torch.arange(n, device="cuda")
    torch.cuda.synchronize(); t0 = time.time()
    outs, ns = bank.run_seq(cod, rws); torch.cuda.synchronize(); t_seq = time.time() - t0
    bad_seq = int(((outs != want) & mask).sum())
    # token by token through step(), all rows at once (padding tokens after a stream's end are ignored)
    bank2 = G.CPUBank(prog, n)
    torch.cuda.synchronize(); t0 = time.time(); outs2 = torch.zeros_like(outs); smax = []
    for t in range(T):
        outs2[:, t] = bank2.step(cod[:, t], n); smax.append(bank2.nsteps[:n].max())
    torch.cuda.synchronize(); t_step = time.time() - t0
    bad_step = int(((outs2 != want) & mask).sum())
    smax = torch.stack(smax).float()
    print(f"{name}: {n} streams, {int(mask.sum())} positions | run_seq mismatches {bad_seq}, {t_seq * 1e3:.0f} ms, "
          f"timeouts {int((ns < 0).sum())} | step mismatches {bad_step}, {t_step / T * 1e3:.2f} ms per token step "
          f"(max steps over rows per token: mean {smax.mean():.0f}, max {smax.max():.0f})")
    fail += bad_seq + bad_step
    if n_circ:
        cc = G.CircuitCPU(prog)
        k = min(n_circ, n); Tk = int(mask[:k].sum(1).max())
        torch.cuda.synchronize(); t0 = time.time()
        oc, tot = cc.run_seq(cod[:k, :Tk]); torch.cuda.synchronize(); tc = time.time() - t0
        bad_c = int(((oc != want[:k, :Tk]) & mask[:k, :Tk]).sum())
        print(f"  circuit backend ({cc.stats['units']} units, {cc.stats['nonzeros']} nonzeros, {cc.stats['layers']} layers): "
              f"{k} streams x {Tk} tokens, mismatches {bad_c}, {int(tot.sum())} instructions in {tc:.1f}s "
              f"({tc / max(1, int(tot.max())) * 1e6:.0f} us per instruction step)")
        fail += bad_c
print("PASS" if fail == 0 else f"FAIL {fail}")
sys.exit(1 if fail else 0)
