"""Drop-in check for one BBH tool: its CPU program (progs/<tool>.py) against the paper's compiled tool, position by position,
on the reference streams of loopcpu/bbh_ref_streams.py. No GPU.

Program contract (same as progs/calc_s4.py):
  progs/<tool>.py          minic program, on_token(c) -> 0 (silent) or k + 1 (the tool writes its output row k)
  progs/<tool>_codes.py    WEIGHTS = {symbol name: int}: the input word is the LINEAR map c = sum of WEIGHTS over the
                           reader's active symbols (the GPU wrapper computes symbols @ wvec); every vocabulary pattern must
                           get a code in 0 .. 2^20 - 1
Checks:
  full     the whole stream from a fresh machine (RAM persists across tokens)
  tail     the engine primes a row with only the last Kt = K + W prompt tokens from a fresh machine: at random positions t,
           a fresh machine fed tokens t - Kt + 1 .. t must give the same output at t
  compiled the compiled program (cpu2 reference interpreter) equals the native one on --n_comp streams; step counts
    python3 loopcpu/check_bbh.py TOOL [--sets union,nocall,calls,passive,gsm] [--n 0] [--n_comp 40] [--show 5]
"""
import os, sys, json, argparse, time, random, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'progs'))
import minic


def load_codes(tool, rd):
    spec = importlib.util.spec_from_file_location(f'{tool}_codes', os.path.join(HERE, 'progs', f'{tool}_codes.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    S = rd['syms']
    for s in mod.WEIGHTS: assert s in S, f'{tool}_codes: unknown symbol {s}'
    w = [int(mod.WEIGHTS.get(s, 0)) for s in S]
    pc = [sum(w[j] for j in p) for p in rd['pat']]
    assert all(0 <= c < (1 << 20) for c in pc), 'code out of range'
    return w, [pc[i] for i in rd['idx']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tool'); ap.add_argument('--dir', default=os.path.join(HERE, 'out', 'bbh'))
    ap.add_argument('--sets', default='union,nocall,calls,passive,gsm'); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--n_comp', type=int, default=40); ap.add_argument('--tail', type=int, default=30, help='tail checks per stream')
    ap.add_argument('--show', type=int, default=5)
    a = ap.parse_args()
    rd = json.load(open(os.path.join(a.dir, f'reader_{a.tool}.json')))
    Kt = rd['K'] + rd['W']
    _, code = load_codes(a.tool, rd)
    path = os.path.join(HERE, 'progs', f'{a.tool}.py')
    prog = minic.compile_file(path) if a.n_comp else None
    if prog: print('program', prog.stats())
    OUT = ['-'] + rd['out']
    rnd = random.Random(0); allok = True
    for name in a.sets.split(','):
        fn = os.path.join(a.dir, f'streams_{name}.jsonl')
        if not os.path.exists(fn): print(name, 'missing'); continue
        rows = [json.loads(l) for l in open(fn)]
        if a.n: rows = rows[:a.n]
        npos = bad = fire = tbad = tn = cbad = 0; steps = []; shown = 0; t0 = time.time()
        for ri, row in enumerate(rows):
            ids, want = row['ids'], row['e'][a.tool]
            cs = [code[t] for t in ids]
            nat = minic.load_native(path)
            got = [nat.on_token(c) for c in cs]
            for t, (g, w) in enumerate(zip(got, want)):
                npos += 1; fire += w > 0
                if g != w:
                    bad += 1
                    if shown < a.show:
                        shown += 1
                        print(f'  {name} row {ri} pos {t}: want {OUT[w]} got {OUT[g] if 0 <= g < len(OUT) else g}; '
                              f'codes ...{cs[max(0, t - 24):t + 1]}')
            for t in rnd.sample(range(len(ids)), min(a.tail, len(ids))):        # prime-from-tail equivalence
                nat2 = minic.load_native(path); g = 0
                for c in cs[max(0, t - Kt + 1):t + 1]: g = nat2.on_token(c)
                tn += 1
                if g != want[t]:
                    tbad += 1
                    if shown < a.show: shown += 1; print(f'  TAIL {name} row {ri} pos {t}: want {OUT[want[t]]} got {g}')
            if prog is not None and ri < a.n_comp:
                m = prog.machine()
                for t, c in enumerate(cs):
                    g, st, ok = m.call(c); steps.append(st)
                    if g != got[t] or not ok: cbad += 1
        allok &= bad == 0 and tbad == 0 and cbad == 0
        ms = f' compiled mismatches {cbad} steps mean {sum(steps) / max(1, len(steps)):.1f} max {max(steps, default=0)}' if steps else ''
        print(f'{name}: streams {len(rows)} positions {npos} nonzero {fire} mismatches {bad} tail {tbad}/{tn}{ms} '
              f'({time.time() - t0:.0f} s)', flush=True)
    print('PASS' if allok else 'FAIL')


if __name__ == '__main__':
    main()
