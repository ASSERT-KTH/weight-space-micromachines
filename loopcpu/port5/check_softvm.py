"""The continuous CPU (softvm.py) at one-hot programs and exact inputs == the reference vm_ref.py.

  1. data  every call of every item of data/{train,dev,train_big}, the calls of one item in sequence (MEM, R kept)
  2. fuzz  random answers: random programs over all 21 ops (memory ops, JNZ loops), integer data, entity words
Compared: the result value (within 1e-5 relative + 1e-5 absolute: soft MUL / DIV do not truncate to 6 decimals), the
result position, and MEM (values and positions) after every call. Calls whose reference result is ERR end the answer.
Also checks that gradients reach P, QA, QB, dv on a soft program.
    python check_softvm.py [--fuzz 3000 --seed 0]     (needs torch; CPU)"""
import os, sys, json, random, argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vm_ref as V
import softvm as SV


def close(a, b):
    return abs(a - b) <= 1e-5 * max(1.0, abs(b)) + 1e-5


def cmp_word(hw, sv, sp):
    v_ok = close(float(sv), hw[0] / V.SCALE)
    if hw[1] >= 0: p_ok = abs(float(sp.sum()) - 1) < 1e-6 and int(sp.argmax()) == hw[1] and float(sp[hw[1]]) > 1 - 1e-6
    else: p_ok = float(sp.abs().sum()) < 1e-6
    return v_ok, p_ok


def run_answer(calls, T, stats, maxerr):
    hs, ss = V.State(), SV.SoftState(T)
    for slots, data in calls:
        tr = []
        hw = V.run_call(hs, [tuple(x) for x in slots], data, trace=tr)
        P, QA, QB = SV.onehot_program(slots)
        dv, dp = SV.exact_words(data, T)
        with torch.no_grad():
            sv, sp = SV.run_call(ss, P, QA, QB, dv, dp, tr)
        stats['calls'] += 1
        if hw == V.ERR: stats['err'] += 1; return
        v_ok, p_ok = cmp_word(hw, sv, sp)
        maxerr[0] = max(maxerr[0], abs(float(sv) - hw[0] / V.SCALE) / max(1.0, abs(hw[0] / V.SCALE)))
        mem_ok = all(all(cmp_word(w, ss.mv[i], ss.mp[i])) for i, w in enumerate(hs.mem))
        stats['bad_v'] += not v_ok; stats['bad_pos'] += not p_ok; stats['bad_mem'] += not mem_ok
        if not (v_ok and p_ok and mem_ok) and len(stats['ex']) < 5:
            stats['ex'].append(dict(slots=slots, data=data, hard=hw, soft=float(sv), trace=tr[:20]))


def data_calls(it):
    out = []
    for c in it['calls']:
        d = [(x['v'], (x['spans'][0][0] if x['spans'] else -1) if x['t'] == 'ENTITY' else -1) for x in c['data']]
        out.append((c['slots'], d + [V.ZERO] * (V.M - len(d))))
    return out


def fuzz_answer(r):
    calls = []
    for _ in range(r.randint(1, 4)):
        data = []
        for m in range(V.M):
            u = r.random()
            data.append(V.ZERO if u < 0.15 else (r.randint(0, 40) * V.SCALE, r.randint(0, 99)) if u < 0.35
                        else (r.choice([r.randint(-30, 40), r.randint(0, 15), r.randint(0, 3)]) * V.SCALE, -1))
        slots = []
        for k in range(V.K):
            o = r.randrange(len(V.OPS))
            if o == V.OP['JNZ'] and r.random() < 0.7: o = V.OP['ADD']
            pick = lambda: r.choice([r.randrange(8), 8 + r.randrange(max(1, k)), 16 + r.randrange(4), 24 + r.randrange(16),
                                     24 + r.randrange(V.NSRC - 24)])
            a, b = pick(), pick()
            if o in (V.OP['LD'], V.OP['ST'], V.OP['SWAP'], V.OP['SUMR'], V.OP['SORT']) and r.random() < 0.7:
                a = 24 + r.randrange(16)
                if o != V.OP['ST']: b = 24 + r.randrange(17) if o in (V.OP['SUMR'], V.OP['SORT']) else 24 + r.randrange(16)
            if o == V.OP['JNZ']: b = 24 + r.randrange(8)
            slots.append([o, a, b])
        calls.append((slots, data))
    return calls


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fuzz', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ok = True
    for split in ('train', 'dev', 'train_big'):
        fn = os.path.join(HERE, 'data', split, 'items.jsonl')
        if not os.path.exists(fn): continue
        st = dict(calls=0, err=0, bad_v=0, bad_pos=0, bad_mem=0, ex=[]); me = [0.0]
        for l in open(fn):
            it = json.loads(l)
            if it['calls']: run_answer(data_calls(it), 2048, st, me)
        print(f"data/{split}: calls {st['calls']} (ERR {st['err']}) mismatches value {st['bad_v']} pos {st['bad_pos']} "
              f"mem {st['bad_mem']}  max rel err {me[0]:.1e}", flush=True)
        for e in st['ex']: print('  ', e)
        ok &= st['bad_v'] + st['bad_pos'] + st['bad_mem'] == 0
    r = random.Random(a.seed)
    st = dict(calls=0, err=0, bad_v=0, bad_pos=0, bad_mem=0, ex=[]); me = [0.0]
    for _ in range(a.fuzz): run_answer(fuzz_answer(r), 100, st, me)
    print(f"fuzz: calls {st['calls']} (ERR {st['err']}) mismatches value {st['bad_v']} pos {st['bad_pos']} "
          f"mem {st['bad_mem']}  max rel err {me[0]:.1e}", flush=True)
    for e in st['ex']: print('  ', e)
    ok &= st['bad_v'] + st['bad_pos'] + st['bad_mem'] == 0
    # gradients
    P = torch.softmax(torch.randn(V.K, len(V.OPS), dtype=SV.F64), -1).requires_grad_()
    QA = torch.softmax(torch.randn(V.K, V.NSRC, dtype=SV.F64), -1).requires_grad_()
    QB = torch.softmax(torch.randn(V.K, V.NSRC, dtype=SV.F64), -1).requires_grad_()
    dv = (torch.rand(V.M, dtype=SV.F64) * 10).requires_grad_()
    v, p = SV.run_call(SV.SoftState(10), P, QA, QB, dv, torch.zeros(V.M, 10, dtype=SV.F64), list(range(V.K)))
    v.backward()
    g = [float(x.grad.abs().sum()) for x in (P, QA, QB, dv)]
    print('grad norms P QA QB dv', ['%.2e' % x for x in g])
    ok &= all(x > 0 for x in g)
    print('PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
