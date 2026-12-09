"""The CPU program loopcpu/progs/slotvm.py == the normative reference vm_ref.py (SPEC.md), exactly (v, pos, ERR).

  1. data    every call of every item of data/{train,dev}/items.jsonl, the calls of one item in sequence on one RAM
             image (data words as in gen_sft.run()), compiled program (cpu2.Machine) vs vm_ref
  2. fuzz    random answers (1..10 calls of random slots and data: large / negative / fractional values near the
             overflow limit, Knuth-division corner limbs, zero divisors, ERR data words, JNZ loops hitting the budget,
             MEM ops with good and bad indices) vs vm_ref; also the program's MEM / R against vm_ref's after each call
  3. native  the compiled program vs the same source run as plain Python (minic.load_native): whole RAM image after
             every call; a few calls also through cpu2.ref_step; --gpu: cpu2_gpu.CPUBank on the data calls (and the
             first --gpu_fuzz fuzz answers) vs cpu2.Machine (result, RAM image, step count)
  4. arith   --arith single-op ADD / SUB / MUL / DIV / MOD calls with Knuth-D corner limbs, mostly in range (native)
  5. circuit --circuit N: the first N dev answers through the compiled ReLU circuit (cpu2.build_cpu2) itself (GPU)
    python3 loopcpu/port5/check_slotvm.py [--fuzz 20000] [--arith 100000] [--seed 0]          (pure Python)
    ... check_slotvm.py --fuzz 5000 --arith 0 --gpu --gpu_fuzz 5000 --circuit 48               (needs torch / triton)
"""
import os, sys, json, random, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vm_ref as V
import slotvm_io as S

K, M = V.K, V.M


def data_words(c):
    out = []
    for d in c['data']:                                    # as gen_sft.run()
        pos = -2 if d['cpu'] else (d['spans'][0][0] if d['spans'] else -1)
        out.append((d['v'], pos if d['t'] == 'ENTITY' else -1))
    return out + [V.ZERO] * (M - len(out))


def dataset_answers(split):
    fn = os.path.join(HERE, 'data', split, 'items.jsonl')
    ans = []
    for l in open(fn):
        it = json.loads(l)
        if it.get('calls'): ans.append([([tuple(x) for x in c['slots']], data_words(c)) for c in it['calls']])
    return ans


# ------------------------------------------------------------------ random answers
CORNER = [0, 1, 2, 499, 500, 501, 998, 999]


def rand_val(r, big=True):
    k = r.random() if big else 0.55 * r.random()
    if k < 0.25: v = r.randrange(0, 20) * V.SCALE                               # small integers (indices, targets)
    elif k < 0.35: v = r.randrange(0, 20) * V.SCALE + r.choice([1, 500000, 999999, r.randrange(V.SCALE)])
    elif k < 0.55: v = r.randrange(10 ** r.randrange(1, 25))                     # any size
    elif k < 0.70: v = sum(r.choice(CORNER + [r.randrange(1000)]) * 1000 ** i for i in range(r.randrange(1, 9)))
    elif k < 0.80: v = V.LIM - r.choice([1, 2, 10 ** 6, r.randrange(1, 10 ** 12)])  # just below the limit
    elif k < 0.90: v = r.choice([10 ** 15, 10 ** 15 + 1, 10 ** 15 - 1, 10 ** 18, 10 ** 12, 10 ** 21, 10 ** 9]) + r.randrange(-3, 4)
    else: v = r.choice([V.LIM // 2, V.LIM // 16, V.LIM // 17, V.LIM // 3, 10 ** 6]) + r.randrange(-2, 3)
    v = max(0, min(v, V.LIM - 1))
    return -v if r.random() < 0.35 else v


def rand_word(r, perr=0.03, big=True):
    if r.random() < perr: return V.ERR
    return (rand_val(r, big), -1 if r.random() < 0.5 else r.randrange(4096))


def rand_src(r, pc):
    k = r.random()
    if k < 0.30: return r.randrange(8)                                          # D
    if k < 0.45: return 8 + (r.randrange(pc) if pc and r.random() < 0.8 else r.randrange(8))   # S (mostly earlier)
    if k < 0.55: return 16 + r.randrange(8)                                     # R
    return 24 + r.randrange(len(V.CONSTS))                                      # C


def rand_slots(r, wild):
    sl = []
    mode = r.random()
    for pc in range(K):
        if mode < 0.2: op = r.choice([1, 2, 3, 4, 5])                           # arithmetic chains
        elif mode < 0.4: op = r.choice([13, 14, 15, 16, 17, 18, 14, 14, 0])      # memory
        elif wild: op = r.randrange(21) if r.random() < 0.97 else r.randrange(21, 40)
        else: op = r.randrange(21)
        a, b = rand_src(r, pc), rand_src(r, pc)
        if op in (13, 14, 15, 16, 17, 18) and r.random() < (0.7 if wild else 0.95):   # mostly valid indices
            if op != 16: a = 24 + r.randrange(16)
            if op in (15, 16) or op >= 17: b = 24 + r.randrange(16)
            if op >= 17 and r.random() < 0.25: b = 7                            # D7 (= 16 in most answers): end index 16
        if op == 19:
            if r.random() < 0.8: b = 24 + r.randrange(8)                        # a valid target (loops when < pc)
            if r.random() < 0.3: a = 24 + r.randrange(1, 16)                    # always taken
        sl.append((op, a, b))
    return sl


UNIT_OPS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


def rand_answer(r):
    """'unit' (one op on two data words, then OUT, per call), 'clean' (no ERR data, ops 1..20) or 'wild'."""
    mode = r.random()
    nc = r.choice([1, 1, 2, 3, 4, 8, 9, 10])
    ans = []
    for _ in range(nc):
        if mode < 0.35:
            op = r.choice(UNIT_OPS[:5] * 3 + UNIT_OPS)
            slots = [(14, 24 + r.randrange(16), r.randrange(4)) for _ in range(r.randrange(3))]
            slots += [(op, 0, 1), (20, 8 + len(slots), 24)]
            slots += [(0, 24, 24)] * (K - len(slots))
            data = [rand_word(r, 0.01) for _ in range(4)]
        else:
            wild = mode >= 0.7
            slots = rand_slots(r, wild)
            data = [rand_word(r, 0.03 if wild else 0, big=wild or r.random() < 0.5) for _ in range(r.randrange(M + 1))]
            if r.random() < 0.7: data = (data + [V.ZERO] * M)[:M - 1] + [(16 * V.SCALE, -1)]
        ans.append((slots, data + [V.ZERO] * (M - len(data))))
    return ans


# ------------------------------------------------------------------ runs
class Stats:
    def __init__(self, name): self.name, self.n, self.bad, self.steps, self.nerr, self.shown, self.nbudget = name, 0, 0, [], 0, 0, 0

    def line(self):
        s = self.steps
        st = f'steps/call mean {sum(s) / max(1, len(s)):.0f} max {max(s, default=0)}' if s else ''
        return f'{self.name}: calls {self.n} (ERR results {self.nerr}, budget ERR {self.nbudget}) mismatches {self.bad} {st}'


def run_answers(vm, answers, stats, native_stats, check_state=True, native=True, show=5):
    for ai, ans in enumerate(answers):
        st = V.State(); ram = vm.new_answer(); ramn = list(ram)
        for ci, (slots, data) in enumerate(ans):
            _Budget.seen = 0
            want = V.run_call(st, slots, data)
            stats.nbudget += _Budget.seen > V.BUDGET
            got, ram, ns = vm.call(ram, slots, data)
            stats.n += 1; stats.steps.append(ns); stats.nerr += want == V.ERR
            ok = got == want
            if ok and check_state: ok = vm.mem_words(ram) == st.mem and vm.r_words(ram) == st.R
            if not ok:
                stats.bad += 1
                if stats.shown < show:
                    stats.shown += 1
                    print(f'  MISMATCH answer {ai} call {ci}: want {want} got {got}\n    slots {slots}\n    data {data}')
            if native:
                gn, ramn = vm.call_native(ramn, slots, data)
                native_stats.n += 1
                if ramn != ram:
                    native_stats.bad += 1
                    if native_stats.shown < show: native_stats.shown += 1; print(f'  NATIVE != COMPILED answer {ai} call {ci}')
                ramn = list(ram)


def limbs_val(r, nl):
    """a magnitude of nl base-1000 limbs drawn from Knuth-D corner limbs (top limb non-zero)"""
    v = sum(r.choice(CORNER + [r.randrange(1000)] * 3) * 1000 ** i for i in range(nl - 1))
    return v + r.choice([1, 2, 499, 500, 501, 998, 999, r.randrange(1, 1000)]) * 1000 ** (nl - 1)


def arith_check(vm, n, seed):
    """n single-op calls (ADD SUB MUL DIV MOD, mostly in range) on the native program vs vm_ref"""
    r = random.Random(seed); s = Stats('arith (native)'); ok_res = 0
    for _ in range(n):
        op = r.choice([1, 2, 3, 4, 5, 4, 5])
        la = r.randrange(1, 9)
        lb = r.randrange(1, 9) if op != 3 else r.randrange(1, max(2, 11 - la))
        av, bv = limbs_val(r, la), limbs_val(r, lb)
        if r.random() < 0.1: bv = av if r.random() < 0.5 else av + r.choice([-1, 1])
        av, bv = (-av if r.random() < 0.4 else av), (-bv if r.random() < 0.4 else bv)
        bv = max(-V.LIM + 1, min(V.LIM - 1, bv)); av = max(-V.LIM + 1, min(V.LIM - 1, av))
        slots = [(op, 0, 1), (20, 8, 24)] + [(0, 24, 24)] * (K - 2)
        data = [(av, -1), (bv, -1)] + [V.ZERO] * (M - 2)
        want = V.run_call(V.State(), slots, data)
        got, _ = vm.call_native(vm.new_answer(), slots, data)
        s.n += 1; ok_res += want != V.ERR
        if got != want:
            s.bad += 1
            if s.bad <= 5: print('  ARITH MISMATCH', op, av, bv, want, got)
    s.nerr = n - ok_res
    print(s.line(), flush=True)
    return s.bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fuzz', type=int, default=20000, help='random answers')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stepper', type=int, default=20, help='dataset calls also run through cpu2.ref_step')
    ap.add_argument('--arith', type=int, default=100000, help='single-op arithmetic calls (native program)')
    ap.add_argument('--gpu', action='store_true'); ap.add_argument('--gpu_fuzz', type=int, default=2000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--circuit', type=int, default=0, help='dev answers run through the compiled ReLU circuit (GPU)')
    a = ap.parse_args()
    vm = S.SlotVM()
    print('program', vm.prog.stats(), vm.sp)
    allok = True
    sets = {sp: dataset_answers(sp) for sp in ('train', 'dev')}
    nat = Stats('native vs compiled (RAM image)')
    for sp, answers in sets.items():
        t0 = time.time(); s = Stats(f'data/{sp}')
        run_answers(vm, answers, s, nat)
        print(s.line(), f'({time.time() - t0:.0f} s)', flush=True); allok &= s.bad == 0
    # cpu2.ref_step (the circuit's step function) on a few dataset calls
    ns = Stats('ref_step vs Machine'); r = random.Random(a.seed)
    for ans in r.sample(sets['dev'], min(a.stepper, len(sets['dev']))):
        ram = vm.new_answer()
        for slots, data in ans:
            w1, r1, s1 = vm.call(ram, slots, data); w2, r2, s2 = vm.call_stepper(ram, slots, data)
            ns.n += 1; ns.bad += (w1, r1, s1) != (w2, r2, s2); ram = r1
    print(ns.line()); allok &= ns.bad == 0
    t0 = time.time(); r = random.Random(a.seed); fz = Stats('fuzz')
    fuzz = [rand_answer(r) for _ in range(a.fuzz)]
    run_answers(vm, fuzz, fz, nat)
    print(fz.line(), f'answers {len(fuzz)} ({time.time() - t0:.0f} s)', flush=True)
    allok &= fz.bad == 0
    print(nat.line()); allok &= nat.bad == 0
    if a.arith: allok &= arith_check(vm, a.arith, a.seed)
    if a.gpu:
        allok &= gpu_check(vm, sets['train'] + sets['dev'], 'data', a.device)
        if fuzz and a.gpu_fuzz: allok &= gpu_check(vm, fuzz[:a.gpu_fuzz], 'fuzz', a.device)
    if a.circuit:
        sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
        allok &= circuit_check(vm, sets['dev'][:a.circuit], a.device)
    print('PASS' if allok else 'FAIL')


class _Budget(int):
    """vm_ref's BUDGET, recording the largest execution count it is compared with (n > BUDGET)"""
    seen = 0

    def __lt__(self, n):
        _Budget.seen = max(_Budget.seen, n); return int.__lt__(self, n)


V.BUDGET = _Budget(V.BUDGET)


def circuit_check(vm, answers, device, max_steps=200000):
    """the compiled ReLU circuit itself (cpu2.build_cpu2 -> micromachines.hdl.ReLUNet), stepped until HALT, on the
    calls of `answers` (one row per answer, calls in sequence) vs cpu2.Machine: RAM image and step count."""
    import torch
    import cpu2 as C
    from micromachines.hdl import ReLUNet
    sp = vm.sp; t0 = time.time()
    comp = C.build_cpu2(sp); stats = C.circuit_stats(comp)
    net = ReLUNet(comp).to(device)
    print(f'circuit {sp}: units {stats["units"]} layers {stats["layers"]} nonzeros {stats["nonzeros"]} '
          f'(with the output layer {net.nnz}) build {time.time() - t0:.0f} s', flush=True)
    rom = torch.tensor(C.encode(sp, vm.prog.rom, [0] * sp.NR, [0] * sp.NM)[sp.ROM0:], device=device)
    n = len(answers); rams = [vm.new_answer() for _ in range(n)]; bad = calls = 0; t0 = time.time()
    for ci in range(max(len(x) for x in answers)):
        idx = [i for i in range(n) if len(answers[i]) > ci]
        mut = torch.tensor([C.encode(sp, [], [0, 1] + [0] * (sp.NR - 2), vm.write_inputs(rams[i], *answers[i][ci]))[:sp.MUT]
                            for i in idx], device=device)
        with torch.no_grad():
            for _ in range(max_steps):
                mut = net(torch.cat([mut, rom[None].expand(len(idx), -1)], 1))
                if bool((mut[:, sp.HALT] > 0.5).all()): break
        for k, i in enumerate(idx):
            pc, halt, steps, R, Mm = C.decode(sp, mut[k].cpu().tolist())
            w, rams[i], sm = vm.call(rams[i], *answers[i][ci])
            calls += 1; bad += not (halt == 1 and Mm == rams[i] and steps == sm and R[2] == 1)
    print(f'ReLU circuit vs Machine: calls {calls} mismatches {bad} ({time.time() - t0:.0f} s)', flush=True)
    return bad == 0


def gpu_check(vm, answers, name, device):
    """CPUBank (one CPU per answer, calls in sequence) vs cpu2.Machine: result word, RAM image, steps."""
    import torch
    t0 = time.time()
    n = len(answers); rams_m = [vm.new_answer() for _ in range(n)]; rams_g = [list(x) for x in rams_m]
    bad = calls = 0; steps = []
    for ci in range(max(len(x) for x in answers)):
        idx = [i for i in range(n) if len(answers[i]) > ci]
        ws, rg, sg = vm.call_batch([rams_g[i] for i in idx], [answers[i][ci][0] for i in idx],
                                   [answers[i][ci][1] for i in idx], device)
        for k, i in enumerate(idx):
            slots, data = answers[i][ci]
            w, rams_m[i], sm = vm.call(rams_m[i], slots, data)
            rams_g[i] = rg[k][:len(rams_m[i])]
            calls += 1; steps.append(sg[k])
            bad += (w, rams_m[i], sm) != (ws[k], rams_g[i], sg[k])
    print(f'GPU CPUBank vs Machine ({name}): calls {calls} mismatches {bad} steps mean {sum(steps) / max(1, calls):.0f} '
          f'max {max(steps)} ({time.time() - t0:.0f} s)', flush=True)
    return bad == 0


if __name__ == '__main__':
    main()
