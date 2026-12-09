"""Unit tests of the Python-tool forced-token decode in rl/library/lib_engine.py (pyT arm). Run with checks/seeds3/pyT/env.sh
from this directory, on one GPU:  python test_forced_decode.py --host HOST [--n 20] [--before PATH/lib_engine.py]
  A  forced decode == reference HF loop: fp32 weights, greedy, --n mixed-test prompts (gsm + bbh). The engine (plain host,
     py tool on, CUDA graphs, bucket compaction) must give the same tokens as a per-prompt HF transformers loop (KV cache,
     argmax) that runs the same tool on the code between the last <tool_call> and </tool_call> and feeds
     <tool_response>OUT</tool_response> back, <= max_calls per row. Also: forced flags == the reference's forced positions.
  B  --py_tool 0 unchanged: the edited engine without the tool vs the engine BEFORE the edit (--before, default the
     code_cpu tree's copy = the repo version before this change), bf16, plain host: greedy and sampled (T 1, G 4, same
     seed) tokens and logps bit-identical.
  C  sampled rollouts with the tool (bf16, T 1, G 8): every forced span equals the tool's output for the code the row wrote
     (re-run on the CPU), forced tokens have logp 0, no row exceeds max_new, call counts <= max_calls.
  D  determinism: two greedy generations of 200 mixed-test prompts with the tool are token-identical.
"""
import os, sys, json, time, argparse, random, importlib.util, torch
CODE = os.environ['WSM_ROOT']
for p in (os.path.join(CODE, 'rl', 'library', 'mixed'), os.path.join(CODE, 'rl', 'library'), os.environ['RLW_DIR']):
    sys.path.insert(0, p)                            # same order as train_library.py: rl/wiring first, gsm_grpo last
sys.path.append(os.path.join(CODE, 'rl', 'gsm_grpo'))
import fastqwen as Q, mixed_task as MT, pytool as PT
import lib_engine as LE
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument('--host', required=True); ap.add_argument('--n', type=int, default=20)
ap.add_argument('--max_new', type=int, default=512); ap.add_argument('--S_max', type=int, default=896)
ap.add_argument('--before', default=os.path.join(CODE, '..', 'code_cpu', 'rl', 'library', 'lib_engine.py'))
ap.add_argument('--parts', default='A,B,C')
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = 'cuda'
tok = AutoTokenizer.from_pretrained(a.host)
pre, QF = MT.prefix_and_qfn(tok)
test = MT.load('test')
rs = random.Random(0)
gsm = [r for r in test if r['type'] == 'gsm']; bbh = [r for r in test if r['type'] == 'bbh']
rs.shuffle(gsm); rs.shuffle(bbh)
items = gsm[:a.n // 2] + bbh[:a.n - a.n // 2]
qids = [QF(r) for r in items]
res = {}


def make_engine(mod, W, pt=None, B_max=32):
    eng = mod.LibEngine(W, pre, tok, None, [], None, None, B_max=B_max, S_max=a.S_max)
    eng.chat_stop = True; eng.imp_on = False
    if pt is not None: eng.set_pytool(pt)
    return eng


@torch.no_grad()
def hf_ref(model, q, pt):
    """greedy HF loop with the same tool and the same stop / length rules as the engine (chat_stop, max_new incl. forced)"""
    ids = torch.tensor([pre + q], device=dev)
    o = model(ids, use_cache=True); pkv = o.past_key_values; lg = o.logits[0, -1]
    gen, forced, ncall = [], [], 0
    while True:
        nxt = int(lg.argmax()); gen.append(nxt); forced.append(0)
        if nxt in (151643, 151645) or len(gen) >= a.max_new: break
        feed = [nxt]
        if nxt == PT.TC_END and ncall < pt.max_calls:
            ncall += 1
            fids, _ = pt.run_many([gen])[0]
            fids = fids[:a.max_new - len(gen)]
            gen += fids; forced += [1] * len(fids); feed += fids
            if len(gen) >= a.max_new: break
        o = model(torch.tensor([feed], device=dev), past_key_values=pkv, use_cache=True)
        pkv = o.past_key_values; lg = o.logits[0, -1]
    return gen, forced


if 'A' in a.parts:
    pt = PT.PyTool(tok)
    W32 = Q.fuse(Q.load_hf_params(name=a.host, dtype=torch.float32), torch.float32)
    eng = make_engine(LE, W32, pt, B_max=32)
    t0 = time.time(); out = eng.generate(qids, G=1, greedy=True, max_new=a.max_new); t_eng = time.time() - t0
    del eng; torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(a.host, dtype=torch.float32, attn_implementation='eager').to(dev).eval()
    same = same_forced = 0; ncalls = 0; first_diff = []
    for j, q in enumerate(qids):
        g, f = hf_ref(model, q, pt)
        e = out['tokens'][j]; ef = out['forced'][j]
        ok = e == g; same += ok; same_forced += (ef == f) if ok else 0
        ncalls += sum(1 for t, ff in zip(g, f) if ff and t == PT.TR)
        if not ok:
            k = next((i for i in range(min(len(e), len(g))) if e[i] != g[i]), min(len(e), len(g)))
            first_diff.append(dict(row=j, pos=k, len_eng=len(e), len_ref=len(g), eng=tok.decode(e[max(0, k - 8):k + 4]), ref=tok.decode(g[max(0, k - 8):k + 4])))
    res['A'] = dict(prompts=len(qids), identical_tokens=same, identical_forced_flags=same_forced, ref_tool_calls=ncalls,
                    rows_with_call=sum(1 for t, f in zip(out['tokens'], out['forced']) if any(f)), engine_s=round(t_eng, 2),
                    first_diffs=first_diff[:5])
    print('A', json.dumps(res['A']), flush=True)
    del model, W32; torch.cuda.empty_cache()

if 'B' in a.parts:
    spec = importlib.util.spec_from_file_location('lib_engine_before', a.before)
    LE0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(LE0)
    W = Q.fuse(Q.load_hf_params(name=a.host, dtype=torch.float32), torch.bfloat16)
    qb = [QF(r) for r in (gsm[:16] + bbh[:16])]
    outs = {}
    for name, mod in (('before', LE0), ('after', LE)):
        eng = make_engine(mod, W, None, B_max=128)
        og = eng.generate(qb, G=1, greedy=True, max_new=a.max_new)
        torch.manual_seed(1234)
        os_ = eng.generate(qb, G=4, T=1.0, max_new=a.max_new)
        outs[name] = (og['tokens'], og['logp'], os_['tokens'], os_['logp'])
        del eng; torch.cuda.empty_cache()
    b, f = outs['before'], outs['after']
    res['B'] = dict(greedy_tokens_identical=b[0] == f[0], greedy_logp_identical=b[1] == f[1],
                    sampled_tokens_identical=b[2] == f[2], sampled_logp_identical=b[3] == f[3],
                    rows_greedy=len(b[0]), rows_sampled=len(b[2]), tokens_sampled=sum(map(len, b[2])))
    print('B', json.dumps(res['B']), flush=True)
    del W; torch.cuda.empty_cache()

if 'C' in a.parts:
    pt = PT.PyTool(tok)
    W = Q.fuse(Q.load_hf_params(name=a.host, dtype=torch.float32), torch.bfloat16)
    eng = make_engine(LE, W, pt, B_max=128)
    qc = [QF(r) for r in (gsm[:8] + bbh[:8])]
    torch.manual_seed(7)
    out = eng.generate(qc, G=8, T=1.0, max_new=a.max_new)
    n_calls = n_ok = n_err = 0; bad = []; lp_bad = 0; over = 0; maxc = 0
    for j, (t, f, lp) in enumerate(zip(out['tokens'], out['forced'], out['logp'])):
        over += len(t) > a.max_new
        lp_bad += sum(1 for ff, l in zip(f, lp) if ff and l != 0.0)
        c = 0; i = 0
        while i < len(t):
            if f[i] and t[i] == PT.TR:
                c += 1; k = i
                while k < len(t) and f[k]: k += 1
                code = PT.extract_code(t[:i], tok)
                o, okk = PT.run_code(code)
                exp = pt.response_ids(o)[:k - i]
                n_calls += 1; n_err += int(not okk)
                if t[i:k] == exp: n_ok += 1
                else: bad.append(dict(row=j, got=tok.decode(t[i:k]), exp=o))
                i = k
            else: i += 1
        maxc = max(maxc, c)
    res['C'] = dict(rows=len(out['tokens']), rows_with_call=sum(1 for f in out['forced'] if any(f)), calls=n_calls,
                    forced_span_correct=n_ok, tool_errors=n_err, forced_logp_nonzero=lp_bad, rows_over_max_new=over,
                    max_calls_in_a_row=maxc, stats=out['stats'], bad=bad[:3])
    print('C', json.dumps(res['C'], default=str), flush=True)
if 'D' in a.parts:                                   # determinism: the same greedy eval twice (as the u0 bit-identity check)
    pt = PT.PyTool(tok)
    W = Q.fuse(Q.load_hf_params(name=a.host, dtype=torch.float32), torch.bfloat16)
    eng = make_engine(LE, W, pt, B_max=128)
    rs2 = random.Random(1); dv = list(test); rs2.shuffle(dv); dv = dv[:200]
    qd = [QF(r) for r in dv]
    o1 = eng.generate(qd, G=1, greedy=True, max_new=a.max_new); o2 = eng.generate(qd, G=1, greedy=True, max_new=a.max_new)
    diff = [j for j in range(len(qd)) if o1['tokens'][j] != o2['tokens'][j]]
    ex = []
    for j in diff[:3]:
        t1, t2 = o1['tokens'][j], o2['tokens'][j]
        k = next((i for i in range(min(len(t1), len(t2))) if t1[i] != t2[i]), 0)
        ex.append(dict(row=j, ctx=tok.decode(t1[max(0, k - 60):k]), run1=tok.decode(t1[k:k + 20]), run2=tok.decode(t2[k:k + 20])))
    res['D'] = dict(prompts=len(qd), rows_differ=len(diff), rows_with_call=sum(1 for f in o1['forced'] if any(f)), examples=ex)
    print('D', json.dumps(res['D']), flush=True)
print('RESULT', json.dumps(res, default=str))
