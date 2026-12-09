"""Latent CPU port (SPEC.md): SFT of host + read heads + write-back on generated, CPU-checked programs, then the offline
gate check: per-head read accuracy (teacher-forced context) split by value category, write decoding, and end-to-end
greedy decoding with the port in the loop (reads -> vm_ref -> write), with the write on and off.

Port: at a <tool_call> token the heads read layer-R states: from its state the K slot programs (op + 2 operands), M
data-word types and pointer queries; keys from every earlier position; LATENT values from the pointed position's state.
The engine forces </tool_call> next and writes the result at the input of layer L there: a number as summed learned
vectors (sign, length, digit per place), a position as a learned projection of that position's layer-L input, ERR as
one vector. Trained: the host (full, as the paper's SFT) + heads + write.
  --resp 1 (variant b): the model then writes <tool_response>RESP</tool_response> itself (normal tokens, normal loss)
  --resp 0 (variant a, latent-only write): no response span; straight to 'The answer is X.'
A detached probe reads intermediate GSM results (never used by the programs) from the first call's state.
  python port_sft.py --out DIR [--steps 80 --R 16 --L 8 --resp 1 --latent_only 0 --train data/train --dev data/dev]"""
import os, sys, json, re, math, random, argparse, time, zlib
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import vm_ref as V
from transformers import AutoTokenizer, AutoModelForCausalLM

SYS = ("You are a careful assistant. For math and reasoning questions, think step by step; your last sentence states the "
       "result as: The answer is X.")                         # = rl/library/mixed/mixed_task.SYS
CPU_ID, END_ID = 151657, 151658                              # <tool_call>, </tool_call> (forced)
K, M, NOPS, NSRC = V.K, V.M, len(V.OPS), V.NSRC
TYPES = ['NONE', 'COPY', 'LATENT', 'ENTITY']
NI, ND = 9, 3                                                 # LATENT value head: integer / decimal digits
UNARY = {V.OP['NOT'], V.OP['LD'], V.OP['OUT']}
COPYRE = re.compile(r'(\d{1,3}(?:,\d{3})+|\d+)?(\.\d+)?$')


# ------------------------------------------------------------------ data
def load_items(path, latent_only=False):
    its = [json.loads(l) for l in open(os.path.join(path, 'items.jsonl'))]
    if latent_only:
        for it in its:
            for c in it['calls']:
                for d in c['data']:
                    if d['t'] == 'COPY': d['t'] = 'LATENT'; d['cat'] = 'literal_latent'
    return its


def value_ok(v):
    a = abs(v)
    return a % (10 ** (6 - ND)) == 0 and a // 10 ** 6 < 10 ** NI


def value_target(v):
    a = abs(v); ip, fp = divmod(a, 10 ** 6); fp //= 10 ** (6 - ND)
    return [int(v < 0)] + [ip // 10 ** p % 10 for p in range(NI)] + [fp // 10 ** p % 10 for p in range(ND)]


def value_of(t):
    s, dig = t[0], t[1:]
    ip = sum(d * 10 ** p for p, d in enumerate(dig[:NI])); fp = sum(d * 10 ** p for p, d in enumerate(dig[NI:]))
    v = ip * 10 ** 6 + fp * 10 ** (6 - ND)
    return -v if s else v


FIN = "\nThink step by step, then finish with a line of the form 'The answer is X.'"


def spans_to_tok(offs, n0, rng_):
    s, e = rng_
    return [n0 + j for j, (a, b) in enumerate(offs) if a < e and b > s and b > a]


def encode(tok, it, resp=1):
    user = it['user'].replace(FIN, '')                      # = mixed_task.user_text: the RL prompts drop this line
    p = tok.apply_chat_template([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    pi, offs = enc['input_ids'], enc['offset_mapping']
    o0 = p.index(user)
    ends = {}
    for i, (s, e) in enumerate(offs):
        for c in range(s, e): ends[c] = i

    def tok_at(ch): return ends.get(o0 + ch)
    comp = it['comp_port'] if resp else it['comp_lat']
    ce = tok(comp + '<|im_end|>', add_special_tokens=False, return_offsets_mapping=True)
    ci, coffs = ce['input_ids'], ce['offset_mapping']
    ids = pi + ci
    xx, j = [], 0                                                  # token positions of each RESP, and of the answer X
    while resp and comp.find('<tool_response>', j) >= 0:
        a0 = comp.find('<tool_response>', j) + len('<tool_response>'); b0 = comp.find('</tool_response>', a0)
        xx.append(spans_to_tok(coffs, len(pi), (a0, b0))); j = b0
    k0 = comp.rfind('The answer is ')
    ans_pos = spans_to_tok(coffs, len(pi), (k0 + 14, len(comp.rstrip().rstrip('.')))) if k0 >= 0 else []
    cpos = [len(pi) + j for j, t in enumerate(ci) if t == CPU_ID]
    if len(cpos) != len(it['calls']): return None
    ent = {d['spans'][0][0]: tok_at(d['spans'][0][1] - 1) for c in it['calls'] for d in c['data'] if d['t'] == 'ENTITY'}
    calls = []
    for c, cp in zip(it['calls'], cpos):
        dw = []
        for d in c['data']:
            if d['cpu']: valid = [cp]
            else: valid = sorted({tok_at(s[1] - 1) for s in d['spans']} - {None})
            if not valid: return None
            if d['t'] == 'LATENT' and not value_ok(d['v']): return None
            dw.append(dict(t=TYPES.index(d['t']), valid=valid, v=d['v'], cat=d['cat']))
        r = c['res']
        if r is not None and r[1] >= 0:
            if ent.get(r[1]) is None: return None
            r = [r[0], ent[r[1]]]                                  # char offset -> token index
        calls.append(dict(cpu=cp, slots=c['slots'], data=dw, res=r, resp=c.get('resp'),
                          xx=xx[len(calls)] if len(xx) > len(calls) else []))
    ent_txt = {tok_at(d['spans'][0][1] - 1): user[d['spans'][0][0]:d['spans'][0][1]]
               for c in it['calls'] for d in c['data'] if d['t'] == 'ENTITY'}
    probe = [p for p in it.get('probe') or [] if value_ok(p['v'])] if calls else []
    return dict(ids=ids, n_prompt=len(pi), calls=calls, item=it, ans_pos=ans_pos, ent_txt=ent_txt, probe=probe)


# ------------------------------------------------------------------ port module
class Port(nn.Module):
    def __init__(s, d, dk=128):
        super().__init__()
        s.ln = nn.LayerNorm(d); s.lnv = nn.LayerNorm(d); s.lnk = nn.LayerNorm(d)
        s.op = nn.Linear(d, K * NOPS); s.opnd = nn.Linear(d, K * 2 * NSRC); s.typ = nn.Linear(d, M * 4)
        s.q = nn.Linear(d, M * dk); s.k = nn.Linear(d, dk); s.dk = dk
        s.val = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, 2 + 10 * (NI + ND)))
        s.w_kind = nn.Parameter(torch.randn(3, d) * 0.02)       # number / position / ERR
        s.w_sign = nn.Parameter(torch.randn(2, d) * 0.02); s.w_len = nn.Parameter(torch.randn(20, d) * 0.02)
        s.w_int = nn.Parameter(torch.randn(18, 10, d) * 0.02); s.w_dec = nn.Parameter(torch.randn(6, 10, d) * 0.02)
        s.w_pos = nn.Linear(d, d, bias=False); nn.init.zeros_(s.w_pos.weight)
        s.gain = nn.Parameter(torch.tensor(1.0))
        s.probe = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, 2 + 10 * (NI + ND)))

    def probe_value(s, h):
        o = s.probe(h.detach())                                    # detached: a measurement, the host is not trained by it
        return o[..., :2], o[..., 2:].reshape(*o.shape[:-1], NI + ND, 10)

    def heads(s, hc):
        """hc (n, d) <cpu> states -> op (n,K,NOPS), opnd (n,K,2,NSRC), typ (n,M,4), q (n,M,dk)"""
        h = s.ln(hc)
        n = h.shape[0]
        return (s.op(h).view(n, K, NOPS), s.opnd(h).view(n, K, 2, NSRC), s.typ(h).view(n, M, 4), s.q(h).view(n, M, s.dk))

    def keys(s, hs): return s.k(s.lnk(hs))

    def value(s, hp):
        o = s.val(s.lnv(hp))
        return o[..., :2], o[..., 2:].reshape(*o.shape[:-1], NI + ND, 10)

    def write(s, spec, hL):
        """spec: ('num', v) | ('pos', p) | ('err',); hL: (T, d) layer-L inputs of this sequence (for 'pos')"""
        if spec[0] == 'err': return s.gain * s.w_kind[2]
        if spec[0] == 'pos': return s.gain * (s.w_kind[1] + s.w_pos(hL[spec[1]].float()))
        v = spec[1]; a = abs(v); ip, fp = divmod(a, 10 ** 6)
        ds = str(ip)
        if len(ds) > 18: return s.gain * s.w_kind[2]
        w = s.w_kind[0] + s.w_sign[int(v < 0)] + s.w_len[len(ds)]
        w = w + sum(s.w_int[p, int(ch)] for p, ch in enumerate(reversed(ds)))
        w = w + sum(s.w_dec[p, int(ch)] for p, ch in enumerate(str(fp).rjust(6, '0')))
        return s.gain * w


class Hooks:
    """capture layer-R outputs; add writes at the input of layer L. Incremental mode keeps per-position caches."""
    def __init__(s, model, port, R, L):
        s.port, s.writes, s.hR, s.hLcache, s.hRcache, s.inc = port, {}, None, None, None, False
        layers = model.model.layers
        s.h1 = layers[R - 1].register_forward_hook(s._cap)
        s.h2 = layers[L].register_forward_pre_hook(s._wr, with_kwargs=True)

    def _cap(s, mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        s.hR = h
        if s.inc: s.hRcache = h[0] if s.hRcache is None else torch.cat([s.hRcache, h[0]], 0)

    def _wr(s, mod, args, kwargs):
        h = args[0] if args else kwargs['hidden_states']
        if s.inc:
            s.hLcache = h[0].detach() if s.hLcache is None else torch.cat([s.hLcache, h[0].detach()], 0)
            src = s.hLcache
            t0 = s.hLcache.shape[0] - h.shape[1]
        else:
            src, t0 = h[0], 0
        if not s.writes: return None
        add = torch.zeros_like(h)
        for pos, spec in s.writes.items():
            if t0 <= pos < t0 + h.shape[1]:
                add[0, pos - t0] = s.port.write(spec, src).to(h.dtype)
        if s.inc: s.writes = {}
        h = h + add
        if args: return (h,) + tuple(args[1:]), kwargs
        kwargs['hidden_states'] = h; return args, kwargs

    def reset(s, inc=False):
        s.writes, s.hR, s.hLcache, s.hRcache, s.inc = {}, None, None, None, inc


def write_spec(res):
    if res is None: return ('err',)
    v, pos = res
    return ('pos', pos) if pos >= 0 else ('num', v)


# ------------------------------------------------------------------ losses
def head_losses(port, hR, ex, tf_stats=None):
    """hR (T, d) layer-R states of one teacher-forced sequence. Returns summed loss over calls, number of terms."""
    calls = ex['calls']
    if not calls: return hR.sum() * 0, 0
    cp = torch.tensor([c['cpu'] for c in calls], device=hR.device)
    op, opnd, typ, q = port.heads(hR[cp].float())
    kk = port.keys(hR.float())                                     # (T, dk)
    loss, n = 0.0, 0
    for i, c in enumerate(calls):
        sl = torch.tensor(c['slots'], device=hR.device)            # (K, 3)
        loss = loss + F.cross_entropy(op[i], sl[:, 0]); n += 1
        ma = sl[:, 0] != 0; mb = ma & torch.tensor([s[0] not in UNARY for s in c['slots']], device=hR.device)
        if ma.any(): loss = loss + F.cross_entropy(opnd[i, :, 0][ma], sl[:, 1][ma]); n += 1
        if mb.any(): loss = loss + F.cross_entropy(opnd[i, :, 1][mb], sl[:, 2][mb]); n += 1
        tt = torch.zeros(M, dtype=torch.long, device=hR.device)
        for m, d in enumerate(c['data']): tt[m] = d['t']
        loss = loss + F.cross_entropy(typ[i], tt); n += 1
        logits = (q[i] @ kk[:c['cpu'] + 1].T) / math.sqrt(port.dk)  # (M, T<=cpu)
        lp = F.log_softmax(logits, -1)
        for m, d in enumerate(c['data']):
            loss = loss - torch.logsumexp(lp[m, d['valid']], 0); n += 1
            if d['t'] == 2:
                sgn, dig = port.value(hR[d['valid'][0]].float())
                tgt = torch.tensor(value_target(d['v']), device=hR.device)
                loss = loss + F.cross_entropy(sgn[None], tgt[:1]) + F.cross_entropy(dig, tgt[1:]); n += 2
    for p in ex['probe']:
        sgn, dig = port.probe_value(hR[calls[0]['cpu']].float())
        tgt = torch.tensor(value_target(p['v']), device=hR.device)
        loss = loss + F.cross_entropy(sgn[None], tgt[:1]) + F.cross_entropy(dig, tgt[1:])
    return loss, n


# ------------------------------------------------------------------ greedy reads -> words
def read_call(port, hRseq, cp, ids, tok, latent_only=False):
    """greedy reads at <cpu> position cp; hRseq (>=cp+1, d). -> slots, data words (vm_ref), raw reads"""
    op, opnd, typ, q = port.heads(hRseq[cp:cp + 1].float())
    kk = port.keys(hRseq[:cp + 1].float())
    ptr = ((q[0] @ kk.T)).argmax(-1).tolist()
    ops = op[0].argmax(-1).tolist(); ab = opnd[0].argmax(-1).tolist(); ty = typ[0].argmax(-1).tolist()
    slots = [(ops[k], ab[k][0], ab[k][1]) for k in range(K)]
    data, raw = [], []
    for m in range(M):
        t, p = ty[m], ptr[m]
        if latent_only and t == 1: t = 2
        if t == 0: w = V.ZERO; val = None
        elif t == 1:
            txt = tok.decode(ids[max(0, p - 24):p + 1])
            mm = COPYRE.search(txt)
            if mm and (mm.group(1) or mm.group(2)):
                val = int(round(float((mm.group(1) or '0').replace(',', '') + (mm.group(2) or '')) * 10 ** 6)); w = (val, -1)
            else: w = V.ERR; val = None
        elif t == 2:
            sgn, dig = port.value(hRseq[p].float())
            val = value_of([int(sgn.argmax())] + dig.argmax(-1).tolist()); w = (val, -1)
        else:
            val = zlib.crc32(tok.decode([ids[p]]).strip().lower().encode()) % 10 ** 9; w = (val * 10 ** 6, p)
        data.append(w); raw.append((t, p, val))
    return slots, data, raw


def answer_of(text):
    m = re.findall(r'[Tt]he answer is\s*(.*?)(?:\.\s*$|\.\s*\n|$)', text.strip())
    return m[-1].strip() if m else None


def norm_ans(x):
    if x is None: return None
    x = x.strip().strip('.').strip()
    mm = re.match(r'^\(?([A-G])\)?$', x)
    if mm: return mm.group(1)
    try: return float(x.replace(',', '').replace('$', ''))
    except ValueError: return x.lower()


def correct(pred, gold):
    a, b = norm_ans(pred), norm_ans(gold)
    if isinstance(a, float) and isinstance(b, float): return abs(a - b) <= 1e-6 * max(1, abs(b))
    return a is not None and a == b


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--host', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--train', default=os.path.join(HERE, 'data', 'train')); ap.add_argument('--dev', default=os.path.join(HERE, 'data', 'dev'))
    ap.add_argument('--union', default=os.path.join(REPO, 'bbh_generic', 'integrate', 'data', 'train_union_v2.jsonl'))
    ap.add_argument('--steps', type=int, default=80); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--port_lr', type=float, default=1e-3)
    ap.add_argument('--R', type=int, default=16); ap.add_argument('--L', type=int, default=8)
    ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--latent_only', type=int, default=0)
    ap.add_argument('--resp', type=int, default=1)
    ap.add_argument('--gen_n', type=int, default=10 ** 9); ap.add_argument('--max_new', type=int, default=320)
    ap.add_argument('--save_host', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.host)
    tr_items = load_items(a.train, a.latent_only); dv_items = load_items(a.dev, a.latent_only)
    ex, drop = [], 0
    for it in tr_items:
        e = encode(tok, it, a.resp)
        if e is None: drop += 1; continue
        ex.append(e)
    for l in open(a.union):                                      # the paper SFT's 100 no-call negatives, as sft_warm.py
        r = json.loads(l)
        if r['team'] != 'nocall': continue
        q = r['prompt'].split('Q: ')[-1]; q = re.sub(r"\nA: Let's think step by step\.?\s*$", '', q).strip()
        comp = re.sub(r'So the answer is (.*?)\.?\s*$', r'The answer is \1.', r['completion'].strip())
        e = encode(tok, dict(user=q, comp_port=comp, comp_lat=comp, calls=[]), a.resp)
        if e: ex.append(e)
    dev = []
    for it in dv_items:
        e = encode(tok, it, a.resp)
        if e is not None: dev.append(e)
    print(f'train {len(ex)} (dropped {drop}) dev {len(dev)}', flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.host, dtype=torch.float32).cuda()
    d = model.config.hidden_size
    port = Port(d).cuda()
    hk = Hooks(model, port, a.R, a.L)
    opt = torch.optim.AdamW([{'params': model.parameters(), 'lr': a.lr, 'base': a.lr},
                             {'params': port.parameters(), 'lr': a.port_lr, 'base': a.port_lr}], betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(a.seed); t0 = time.time()
    log = open(os.path.join(a.out, 'train.jsonl'), 'w')
    for step in range(1, a.steps + 1):
        f = min(1.0, step / 5) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups: g['lr'] = g['base'] * f
        batch = rng.sample(ex, a.bs)
        ntok = sum(len(e['ids']) - e['n_prompt'] for e in batch); ncall = max(1, sum(len(e['calls']) for e in batch))
        tl, th = 0.0, 0.0
        for e in batch:
            hk.reset(); hk.writes = {c['cpu'] + 1: write_spec(c['res']) for c in e['calls']}
            ids = torch.tensor([e['ids']]).cuda()
            lab = [-100] * e['n_prompt'] + e['ids'][e['n_prompt']:]
            lab = [-100 if t == END_ID else t for t in lab]
            lab = torch.tensor([lab]).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(ids, labels=lab)
            lm = out.loss * (len(e['ids']) - e['n_prompt']) / ntok
            hl, n = head_losses(port, hk.hR[0], e)
            loss = lm + a.lam * hl / ncall
            loss.backward(); tl += float(lm); th += float(hl) / ncall
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(port.parameters()), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == 1:
            print(f'step {step} lm {tl:.4f} heads {th:.4f} ({time.time() - t0:.0f}s)', flush=True)
        log.write(json.dumps(dict(step=step, lm=tl, heads=th)) + '\n'); log.flush()
    torch.save(port.state_dict(), os.path.join(a.out, 'port.pt'))
    if a.save_host: model.to(torch.bfloat16).save_pretrained(os.path.join(a.out, 'host')); model.float()
    model.eval()
    res = evaluate(a, tok, model, port, hk, dev)
    json.dump(dict(vars(a), **res), open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
    print(json.dumps(res['summary'], indent=1), flush=True)


@torch.no_grad()
def evaluate(a, tok, model, port, hk, dev):
    from collections import defaultdict
    S = defaultdict(lambda: [0, 0])

    def acc(k, ok): S[k][0] += int(ok); S[k][1] += 1
    # ---- 1. teacher-forced reads
    for e in dev:
        if not e['calls']: continue
        hk.reset(); hk.writes = {c['cpu'] + 1: write_spec(c['res']) for c in e['calls']}
        ids_t = torch.tensor([e['ids']]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            am_w = model(ids_t).logits[0].argmax(-1).tolist()
        hR = hk.hR[0]
        hk.reset()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            am_n = model(ids_t).logits[0].argmax(-1).tolist()
        task = e['item']['task']

        def tf_ok(am, pos): return bool(pos) and all(am[j - 1] == e['ids'][j] for j in pos)
        for mode, am in (('write', am_w), ('nowrite', am_n)):     # write decoding with the gold result written
            for c in e['calls']:
                if c['xx']: acc(f'tf_resp_{mode}', tf_ok(am, c['xx'])); acc(f'tf_resp_{mode}/{task}', tf_ok(am, c['xx']))
            acc(f'tf_ans_{mode}', tf_ok(am, e['ans_pos'])); acc(f'tf_ans_{mode}/{task}', tf_ok(am, e['ans_pos']))
        for p in e['probe']:
            sgn, dig = port.probe_value(hR[e['calls'][0]['cpu']].float())
            acc(f'probe/{p["cat"]}', value_of([int(sgn.argmax())] + dig.argmax(-1).tolist()) == p['v'])
        st = V.State(); fin = None
        for c in e['calls']:
            slots, data, raw = read_call(port, hR, c['cpu'], e['ids'], tok, a.latent_only)
            gs = c['slots']
            for k in range(K):
                acc('op', slots[k][0] == gs[k][0])
                if gs[k][0]: acc('opnd', slots[k][1] == gs[k][1])
                if gs[k][0] and gs[k][0] not in UNARY: acc('opnd', slots[k][2] == gs[k][2])
            prog_ok = all(slots[k][0] == gs[k][0] and (not gs[k][0] or slots[k][1] == gs[k][1]) and
                          (not gs[k][0] or gs[k][0] in UNARY or slots[k][2] == gs[k][2]) for k in range(K))
            acc('program_exact', prog_ok); acc(f'program_exact/{task}', prog_ok)
            dw_ok = True
            for m in range(M):
                gd = c['data'][m] if m < len(c['data']) else None
                t, p, val = raw[m]
                if gd is None: acc('type_none', t == 0); dw_ok &= t == 0; continue
                cat = gd['cat']
                tok_ok = t == gd['t']; p_ok = p in gd['valid']
                acc(f'type/{cat}', tok_ok); acc(f'ptr/{cat}', p_ok)
                if gd['t'] == 2:
                    sgn, dig = port.value(hR[gd['valid'][0]].float())
                    v_ok = value_of([int(sgn.argmax())] + dig.argmax(-1).tolist()) == gd['v']
                    acc(f'value@gold_ptr/{cat}', v_ok)
                    full = tok_ok and p_ok and v_ok
                elif gd['t'] == 1: full = tok_ok and p_ok and data[m] != V.ERR and data[m][0] == gd['v']
                else: full = tok_ok and p_ok
                acc(f'word/{cat}', full); dw_ok &= full
            acc('call_exact', prog_ok and dw_ok); acc(f'call_exact/{task}', prog_ok and dw_ok)
            fin = V.run_call(st, slots, data)
        g = e['calls'][-1]['res']
        ok = fin != V.ERR and g is not None and (fin[0] == g[0] if g[1] < 0 else fin[1] == e['calls'][-1]['res'][1] or
                                                 _same_entity(e, fin, g, tok))
        acc('tf_result', ok); acc(f'tf_result/{task}', ok)
    # ---- 2. end-to-end greedy decode with the port in the loop (and with the port's write off)
    gen_rows = []
    for mode in ('port', 'nowrite'):
        for e in dev[:a.gen_n]:
            txt, ncall, rtxt = generate(a, tok, model, port, hk, e, write=(mode == 'port'))
            ok = correct(answer_of(txt), e['item']['gold'])
            task = e['item']['task']
            got = re.findall(r'<tool_response>(.*?)</tool_response>', txt, re.S)
            for j, r in enumerate(rtxt):                            # write decoding in the loop: RESP == what the CPU returned
                if a.resp:
                    m_ok = j < len(got) and got[j].strip() == r
                    acc(f'resp_eq_cpu_{mode}', m_ok); acc(f'resp_eq_cpu_{mode}/{task}', m_ok)
            acc(f'e2e_{mode}', ok); acc(f'e2e_{mode}/{task}', ok); acc(f'e2e_{mode}/kind:{e["item"]["kind"]}', ok)
            acc(f'calls_{mode}', ncall > 0)
            if mode == 'port': gen_rows.append(dict(id=e['item']['id'], task=task, gold=e['item']['gold'], ok=ok, ncall=ncall, cpu=rtxt, text=txt[:600]))
    with open(os.path.join(a.out, 'gen_dev.jsonl'), 'w') as f:
        for r in gen_rows: f.write(json.dumps(r) + '\n')
    summ = {k: [round(100 * v[0] / max(1, v[1]), 1), v[1]] for k, v in sorted(S.items())}
    return dict(summary=summ)


def _same_entity(e, fin, g, tok):
    """an entity result counts if it points into the same entity name (any token of the gold span's word)"""
    return fin[1] == g[1]


@torch.no_grad()
def generate(a, tok, model, port, hk, e, write=True):
    ids = list(e['ids'][:e['n_prompt']])
    hk.reset(inc=True)
    st = V.State(); ncall = 0; rtxt = []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(torch.tensor([ids]).cuda(), use_cache=True)
    pkv = out.past_key_values; logits = out.logits[0, -1]
    gen = []
    for _ in range(a.max_new):
        nxt = int(logits.argmax())
        if nxt in (tok.eos_token_id, 151645): break
        feed = nxt
        ids.append(feed); gen.append(feed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(torch.tensor([[feed]]).cuda(), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values; logits = out.logits[0, -1]
        if feed == CPU_ID and ncall < V.NCALL:
            cp = len(ids) - 1
            slots, data, raw = read_call(port, hk.hRcache, cp, ids, tok, a.latent_only)
            res = V.run_call(st, slots, data); ncall += 1
            rtxt.append('ERR' if res == V.ERR else V.fmt((res[0], -1)) if res[1] < 0 else
                        e['ent_txt'].get(res[1], tok.decode([ids[res[1]]]).strip()))
            if write: hk.writes = {cp + 1: write_spec(None if res == V.ERR else res)}
            ids.append(END_ID); gen.append(END_ID)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(torch.tensor([[END_ID]]).cuda(), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values; logits = out.logits[0, -1]
    hk.reset()
    return tok.decode(gen, skip_special_tokens=False), ncall, rtxt


if __name__ == '__main__':
    main()
