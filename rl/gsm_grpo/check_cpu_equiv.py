"""Drop-in check inside the RL engine: the universal-CPU implant (cpu_implant.CPUCalcImplant) against the paper's
calc_s4 (implant.CalcImplant), same host, same prompts.
  1. greedy decode (engine, bf16): identical tokens and identical write flags, row by row
  2. sampled decode (T = 1, same seed): identical tokens / flags
  3. teacher-forced full() on the decoded rows: identical e at every position
  4. timing of the decode step with each implant, and of full()
    python check_cpu_equiv.py [--n 256] [--G 4]
"""
import os, sys, time, json, argparse, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, fastqwen as Q
from engine import Engine
from implant import CalcImplant
from cpu_implant import CPUCalcImplant
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=256); ap.add_argument('--G', type=int, default=4)
ap.add_argument('--max_new', type=int, default=320); ap.add_argument('--calc_fused', type=int, default=1); ap.add_argument('--out', default='runs/check_cpu_equiv.json')
a = ap.parse_args()
dev = 'cuda'
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base')
hf = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B-Base', dtype=torch.bfloat16).to(dev).eval()   # as train2.py
pre, shot_q = C.prefix_ids(tok)
rows = C.load_train('B', shot_q=shot_q)
items = [r for r in rows if r['kind'] == 'gsm'][:a.n // 2] + [r for r in rows if r['kind'] == 'scaled'][:a.n // 2]
qids = [C.q_ids(tok, r['q']) for r in items]
W = Q.fuse(Q.load_hf_params(dtype=torch.bfloat16), torch.bfloat16)
res = {'n': len(items), 'G': a.G, 'calc_fused': a.calc_fused}
out = {}
for name, Impl in (('calc', CalcImplant), ('cpu', CPUCalcImplant)):
    imp = Impl(hf, tok, 512, fused=bool(a.calc_fused) if name == 'calc' else True)
    eng = Engine(W, pre, tok, implant=imp, B_max=512, S_max=544)
    r = {}
    for mode, G, greedy in (('greedy', 1, True), ('sample', a.G, False)):
        torch.manual_seed(1234)
        eng.generate(qids[:8], G=G, greedy=greedy, max_new=a.max_new)     # warm-up (graph capture)
        torch.manual_seed(1234); torch.cuda.synchronize(); t0 = time.time()
        g = eng.generate(qids, G=G, greedy=greedy, max_new=a.max_new)
        torch.cuda.synchronize(); dt = time.time() - t0
        toks, wfl = g['tokens'], g['wflag']
        r[mode] = dict(tokens=toks, wflag=[list(map(int, w)) for w in wfl], secs=dt, ntok=sum(map(len, toks)))
    # teacher-forced e on the greedy rows (prefix tail + question + answer)
    Kt = imp.K + imp.W
    src = out['calc']['greedy']['tokens'] if 'calc' in out else r['greedy']['tokens']   # the same sequences for both
    seqs = [pre[-Kt:] + q + t for q, t in zip(qids, src)]
    Tm = max(map(len, seqs))
    full = torch.tensor([s + [eng.eos] * (Tm - len(s)) for s in seqs], device=dev)
    torch.cuda.synchronize(); t0 = time.time()
    e = imp.full(W['E'][full]); torch.cuda.synchronize(); r['full_secs'] = time.time() - t0
    r['full_e'] = [(e[i, :len(s)].argmax(-1) + 1) * (e[i, :len(s)].sum(-1) > 0) for i, s in enumerate(seqs)]
    r['acc_greedy'] = 100 * sum(C.score(tok, x, it['gold'])[0] for x, it in zip(r['greedy']['tokens'], items)) / len(items)
    out[name] = r
    r['seqs'] = seqs
    del eng, imp; torch.cuda.empty_cache()
fail = 0
for mode in ('greedy', 'sample'):
    A, B = out['calc'][mode], out['cpu'][mode]
    same_t = sum(x == y for x, y in zip(A['tokens'], B['tokens'])); same_w = sum(x == y for x, y in zip(A['wflag'], B['wflag']))
    nw = sum(sum(w) for w in A['wflag'])
    res[mode] = dict(rows=len(A['tokens']), identical_tokens=same_t, identical_wflags=same_w, writes=nw,
                     tok_s_calc=round(A['ntok'] / A['secs']), tok_s_cpu=round(B['ntok'] / B['secs']),
                     secs_calc=round(A['secs'], 2), secs_cpu=round(B['secs'], 2))
    fail += (same_t != len(A['tokens'])) + (same_w != len(A['tokens']))
ne = sum(int((x != y).sum()) for x, y in zip(out['calc']['full_e'], out['cpu']['full_e']))
res['full'] = dict(positions=sum(len(x) for x in out['calc']['full_e']), mismatches=ne,
                   nonzero=sum(int((x > 0).sum()) for x in out['calc']['full_e']),
                   secs_calc=round(out['calc']['full_secs'], 3), secs_cpu=round(out['cpu']['full_secs'], 3))
res['acc_greedy'] = dict(calc=out['calc']['acc_greedy'], cpu=out['cpu']['acc_greedy'])
fail += ne > 0
# first differences, for diagnosis
A, B = out['calc']['greedy'], out['cpu']['greedy']; shown = 0
for i, (x, y) in enumerate(zip(A['tokens'], B['tokens'])):
    if x != y and shown < 3:
        j = next(k for k in range(min(len(x), len(y)) + 1) if k >= min(len(x), len(y)) or x[k] != y[k])
        print(f'row {i} first diff at {j}: calc {tok.decode(x[max(0, j - 30):j + 5])!r} | cpu {tok.decode(y[max(0, j - 30):j + 5])!r}')
        print('   wflag calc', A['wflag'][i][max(0, j - 10):j + 5], 'cpu', B['wflag'][i][max(0, j - 10):j + 5])
        shown += 1
for i, (x, y) in enumerate(zip(out['calc']['full_e'], out['cpu']['full_e'])):
    if (x != y).any() and shown < 6:
        j = int((x != y).nonzero()[0]); s_ = out['calc']['seqs'][i]
        print(f'full row {i} pos {j}: calc e {x[max(0, j - 8):j + 3].tolist()} cpu e {y[max(0, j - 8):j + 3].tolist()} text {tok.decode(s_[max(0, j - 30):j + 1])!r}')
        shown += 1
print(json.dumps(res, indent=1))
json.dump(res, open(a.out, 'w'), indent=1)
print('PASS' if not fail else 'FAIL')
