"""Exactness of the compiled CPU step and halt loops (loopcpu/cpu.py), no model needed.

1. Random programs: every ROM field random (used or not), random registers (zeros, single digits, full width), random
   start states (pc anywhere incl. past the end, some already halted). The compiled step's full mutable state (pc,
   halt, steps, registers) must equal the plain-Python interpreter (cpu.ref_step) after EVERY step.
2. Task programs (mul_add, sum, gcd, fib) on random inputs: run_var to HALT; result = the formula, final state =
   the interpreter's.
3. run_fixed and run_var give identical final states and gates, on a batch mixing halting and non-halting programs.
4. Timeout -> G = 0 and gated output digits all zero.
    python tests/test_cpu.py [N_PROG=2000] [T=64] [SEED=0]
"""
import os, sys, random, statistics
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loopcpu"))
import torch
import cpu as C

N_PROG = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
T = int(sys.argv[2]) if len(sys.argv) > 2 else 64
r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
fail = 0


def rand_regs(sp):
    return [r.choice([0, 0, r.randrange(10), r.randrange(100), r.randrange(10 ** sp.ND), 10 ** sp.ND - 1]) for _ in range(sp.NR)]


for dev in devs:
    M = C.CPU(dev=dev); sp = M.sp
    print(f"[{dev}] circuit {M.net.n_units} units, {M.net.nnz} nonzeros, {M.n_layers} ReLU layers; state {sp.size} "
          f"(mutable {sp.MUT}); N={sp.N} NR={sp.NR} ND={sp.ND}")

    # 1. random programs, every step
    n = N_PROG if dev == devs[-1] else N_PROG // 4
    progs = [C.random_slots(sp, r) for _ in range(n)]
    sts = [(r.randrange(sp.N + 1) if i % 4 == 0 else 0, int(i % 9 == 0), r.randrange(50) if i % 5 == 0 else 0, rand_regs(sp))
           for i in range(n)]
    x = torch.tensor([C.encode(sp, s, st[3], *st[:3]) for s, st in zip(progs, sts)], device=dev)
    bad_steps = 0; ops_seen = {}
    for t in range(T):
        for s, st in zip(progs, sts):
            o = s[st[0]][0] if st[0] < sp.N and not st[1] else ("halted" if st[1] else "HALT")
            ops_seen[o or "HALT"] = ops_seen.get(o or "HALT", 0) + 1
        sts = [C.ref_step(sp, s, st) for s, st in zip(progs, sts)]
        x = M.step(x)
        want = torch.tensor([C.encode(sp, [], st[3], *st[:3])[:sp.MUT] for st in sts], device=dev)
        bad = (x[:, :sp.MUT] != want).any(1)
        bad_steps += int(bad.sum())
        if bad.any() and fail < 3:
            i = int(bad.nonzero()[0]); print("  mismatch prog", i, "step", t, C.decode(sp, x[i].tolist()), sts[i]); fail += 1
    print(f"  random programs: {n} programs x {T} steps = {n * T} steps, {bad_steps} state mismatches; "
          f"instructions executed: {dict(sorted(ops_seen.items()))}")
    fail += bad_steps

    # 2. task programs to HALT
    for name, (build, sample, want_fn) in C.TASKS.items():
        args = [sample(r) for _ in range(500)]; built = [build(*a) for a in args]
        xf, G, st = M.run_var(M.state([(s, g) for s, g, _ in built]), 4096)
        wrong = 0
        for i, (s, g, q) in enumerate(built):
            ref = C.ref_run(sp, s, g, 4096)
            got = C.decode(sp, xf[i].tolist())
            if got != (ref[0], ref[1], ref[2], list(ref[3])) or got[3][q] != want_fn(*args[i]) or not ref[1]: wrong += 1
        s_ = st.tolist()
        print(f"  {name:8s} 500 inputs: {wrong} wrong; halted {int(G.sum())}; steps min {min(s_)} median "
              f"{statistics.median(s_)} max {max(s_)}")
        fail += wrong

    # 3. fixed vs variable loop, mixed halting / timing-out batch
    mix = [C.TASKS[k][0](*C.TASKS[k][1](r))[:2] for k in r.choices(list(C.TASKS), k=200)]
    mix += [C.prog_gcd(0, r.randint(1, 9), 5)[:2] for _ in range(20)]                     # never halts
    mix += [(C.random_slots(sp, r), rand_regs(sp)) for _ in range(100)]
    x0 = M.state(mix)
    for budget in (40, 300):
        a = M.run_var(x0, budget); b = M.run_fixed(x0, budget)
        same = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        refs = [C.ref_run(sp, s, g, budget) for s, g in mix]
        refok = all(C.decode(sp, a[0][i].tolist()) == (rf[0], rf[1], rf[2], list(rf[3])) for i, rf in enumerate(refs))
        print(f"  fixed vs variable loop, budget {budget}: identical {same}; match interpreter {refok}; "
              f"halted {int(a[1].sum())}/{len(mix)}")
        fail += (not same) + (not refok)

    # 4. timeout -> silent
    tb = [C.prog_gcd(0, 7, 5), C.prog_mul_add(23, 9, 40)]
    xf, G, st = M.run_var(M.state([(s, g) for s, g, _ in tb]), 20)                   # gcd(0,.) loops; mul_add needs 4*9+2 = 38
    gated = M.reg_digits(xf, 2, G)
    ok = G.tolist() == [0.0, 0.0] and float(gated.abs().sum()) == 0.0
    xf, G2, _ = M.run_var(M.state([(s, g) for s, g, _ in tb[1:]]), 38)
    ok = ok and G2.tolist() == [1.0] and int(M.reg_value(xf, 2)) == 23 * 9 + 40
    print(f"  timeout -> G = 0 and silent output: {ok} (steps at timeout {st.tolist()})")
    fail += not ok

print("PASS" if fail == 0 else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
