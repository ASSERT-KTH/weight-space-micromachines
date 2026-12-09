"""Reference streams for the drop-in BBH tools: the 8 generic tools of the mixed task (integ.TOOLS_V2: track_gen,
order_gen, interval_gen, turtle_gen, truth_gen, expr_gen, calc_gen, bool_gen), attached exactly as
rl/library/train_library.py attaches them (prep_call_tokens on the base checkpoint, integ.attach_all with the calc veto).
Each tool's CPU program (loopcpu/progs/<tool>.py) must reproduce the tool's e at every position of these streams
(loopcpu/check_bbh.py, no GPU).

Streams (token lists), decoded with ALL tools attached: whenever a tool fires, its own output is appended (the token its
output row writes; calc_gen's OS is the host's ' ', its OE ends the answer); the template's own answer right after a
burst (a '<tool_response>...</tool_response>' block, or the number / True / False after '=') is then skipped.
  union    the SFT transcripts with tool calls (bbh_generic/integrate/data/{train_union_v2,multi_v2,c_passive_v2}.jsonl)
  nocall   transcripts without calls (nocall_v2) and the mixed-task prompts (rl/library/mixed/train.jsonl, 600)
  calls    synthetic calls of the 5 call tools in random context: valid, at and past the limits, and mutated
  passive  synthetic text with arithmetic / boolean expressions before '=' (expr_gen / calc_gen / bool_gen), mutated
  gsm      GSM8K train solutions
Outputs (--out, default loopcpu/out/bbh):
  reader_<tool>.json   syms, out, out token ids, and the reader over the whole vocabulary: distinct multi-hot patterns
                       'pat' (lists of symbol indices) and 'idx' (pattern index of every vocabulary id)
  streams_<set>.jsonl  {"ids": [...], "e": {tool: [0 = silent, k + 1 = output k]}}
    python loopcpu/bbh_ref_streams.py [--n_calls 4000] [--n_passive 3000]
"""
import os, sys, json, random, re, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
INTEG = os.path.join(REPO, 'bbh_generic', 'integrate', 'code')
sys.path.insert(0, INTEG)
import integ                                                     # registers the Team A / B / C specs
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from micromachines.specs import SPECS

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(HERE, 'out', 'bbh')); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--n_calls', type=int, default=4000); ap.add_argument('--n_passive', type=int, default=3000)
ap.add_argument('--n_gsm', type=int, default=400); ap.add_argument('--n_mixed', type=int, default=600)
ap.add_argument('--B', type=int, default=256); ap.add_argument('--max_len', type=int, default=1400)
ap.add_argument('--host', default='Qwen/Qwen3-0.6B-Base'); ap.add_argument('--sets', default='union,nocall,calls,passive,gsm')
ap.add_argument('--reader_only', type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'cuda'
TOOLS = list(integ.TOOLS_V2)
tok = AutoTokenizer.from_pretrained(a.host)
hf = AutoModelForCausalLM.from_pretrained(a.host, dtype=torch.bfloat16).to(dev).eval()
env_ids = [tok.convert_tokens_to_ids(t) for t in ('<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>')]
Er = hf.get_input_embeddings().weight.detach()[env_ids].float()
if bool((Er[1:] - Er[0]).abs().max() < 1e-6):
    with torch.no_grad(): integ.prep_call_tokens(hf, tok)
E0 = hf.get_input_embeddings().weight.detach().clone()
A = integ.attach_all(hf, tok, tuple(TOOLS), veto=integ.VETO if os.path.exists(integ.VETO) else None)
A.detach()
NETS = {n: A.nets[n] for n in TOOLS}
for M in NETS.values():
    for t in list(M.parameters()) + list(M.buffers()): t.requires_grad_(False)
first = lambda v: v[0] if isinstance(v, (list, tuple)) else v


class DenseStack(torch.nn.Module):          # = rl/library/lib_engine.DenseStack (dense per-layer matrices, same arithmetic)
    def __init__(self, ref):
        super().__init__()
        net = getattr(ref, 'net', ref); self.dt = torch.float64 if hasattr(ref, 'net') else torch.float32
        self.layers = []; dv = net.b0.device
        for l in range(net.L + 1):
            idx = getattr(net, f'i{l}').to(dv); sh = getattr(net, f'shape{l}')
            Wd = torch.zeros(sh, dtype=self.dt, device=dv); wi = getattr(net, f'wi{l}'); Wd[wi[0], wi[1]] = getattr(net, f'wv{l}').to(self.dt)
            self.layers.append((idx, Wd.contiguous(), getattr(net, f'b{l}').to(self.dt)[:, None].contiguous()))
        self.n_units = net.n_units

    def forward(self, x):
        sh = x.shape; xf = x.reshape(-1, sh[-1]).to(self.dt); B, n_in = xf.shape
        wires = torch.empty(n_in + self.n_units, B, dtype=self.dt, device=xf.device); wires[:n_in] = xf.T; p = n_in
        for idx, Wd, b in self.layers[:-1]:
            k = Wd.shape[0]; torch.addmm(b, Wd, wires.index_select(0, idx), out=wires[p:p + k]); wires[p:p + k].relu_(); p += k
        idx, Wd, b = self.layers[-1]
        return torch.addmm(b, Wd, wires.index_select(0, idx)).T.to(torch.float32).reshape(*sh[:-1], -1)


SLOW = {}                                     # tool -> reference stack1 (teacher forcing uses the reference)
for n, M in NETS.items():
    net1 = getattr(M.stack1, 'net', M.stack1)
    if net1.L >= 200:
        g = torch.Generator(device=dev).manual_seed(7)
        x = (torch.rand(256, 1, M.K * M.NS, device=dev, generator=g) < 0.15).float()
        fast = DenseStack(M.stack1)
        with torch.no_grad(): print(n, 'dense == reference on random 0/1 windows:', bool(torch.equal(M.stack1(x).float(), fast(x))), flush=True)
        SLOW[n] = M.stack1; M.stack1 = fast
        print('dense stack1 for', n, 'layers', net1.L, flush=True)
enc = lambda s: tok(s, add_special_tokens=False)['input_ids']

# ---- readers + output tokens
OUTTOK = {}
for n, M in NETS.items():
    sp = SPECS[n]
    with torch.no_grad():
        sym = torch.cat([M.symbols(E0[i:i + 8192]) for i in range(0, E0.shape[0], 8192)])
    assert ((sym == 0) | (sym == 1)).all(), n
    rows = [tuple(j for j, v in enumerate(r) if v) for r in sym.cpu().numpy().astype(int).tolist()]
    pats = sorted(set(rows)); pi = {p: i for i, p in enumerate(pats)}
    otok = []
    for o in sp['out']:
        t = first(sp['text'].get(o, ''))
        ids = enc(t) if t else []
        otok.append(ids)
    if n == 'calc_gen':                                   # veto tool: OS = the host's ' ', OE = no token (end of the answer)
        otok[sp['out'].index('OS')] = enc(' '); otok[sp['out'].index('OE')] = []
    OUTTOK[n] = otok
    json.dump(dict(tool=n, syms=sp['syms'], out=sp['out'], out_tok=otok, key=sp['key'], K=sp['K'], W=sp['W'],
                   text={k: (list(v) if isinstance(v, tuple) else v) for k, v in sp['text'].items() if isinstance(v, (str, tuple, list))},
                   pat=[list(p) for p in pats], idx=[pi[r] for r in rows], vocab=E0.shape[0]),
              open(os.path.join(a.out, f'reader_{n}.json'), 'w'))
    print(f'reader {n}: syms {len(sp["syms"])} out {len(sp["out"])} K {sp["K"]} W {sp["W"]} patterns {len(pats)}', flush=True)
if a.reader_only: sys.exit(0)

# ---- templates: list of (kind, text); kind 't' host text, 'f' the template's own answer (skipped after a tool burst)
FALLBACK = re.compile(r'(<tool_response>.*?</tool_response>)|(?<==)( ?\$?-?\d[\d,]*(?:\.\d+)?| True| False)', re.S)


def segment(text):
    out, p = [], 0
    for m in FALLBACK.finditer(text):
        if m.start() > p: out.append(('t', text[p:m.start()]))
        out.append(('f', m.group(0))); p = m.end()
    if p < len(text): out.append(('t', text[p:]))
    return out


r = random.Random(a.seed)
CS, CE, OS_, OE_ = '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>'
CTX_L = ['', 'So ', 'Let me use the tool.\n', 'Objects: 1 = Alice, 2 = Bob.\n', 'Step 1: ', '\n', 'We compute ', 'A: ']
CTX_R = ['', '\nSo the answer is 3.', ' Therefore (A).', '\n', '. Done.', ' = 4', '\nThe answer is True.']


def mutate(s, alphabet):
    s = list(s)
    for _ in range(r.choice([1, 1, 1, 2, 3])):
        k = r.randrange(len(s) + 1); op = r.random()
        if op < 0.35 and s: del s[min(k, len(s) - 1)]
        elif op < 0.7: s.insert(k, r.choice(alphabet))
        elif s: s[min(k, len(s) - 1)] = r.choice(alphabet)
    return ''.join(s)


def gen_track():
    n = r.choice([1, 2, 3, 3, 5, 5, 7, 9, 9, 10])
    st = ''.join(str(r.randrange(10)) for _ in range(n))
    nops = r.choice([0, 1, 2, 3, 5, 8, 12, 20, 21])
    ops = []
    for _ in range(nops):
        i, j = r.randint(1, max(1, n + (1 if r.random() < 0.05 else 0))), r.randint(1, max(1, n))
        k = r.random()
        ops.append(f'{i}{j}' if k < 0.6 else (f'{i}={r.randrange(10)}' if k < 0.8 else f'{i}<{j}'))
    q = r.choice(['', '', f'?{r.randint(1, max(1, n))}', f'@{r.randrange(10)}', f'?{r.randint(0, 9)}'])
    return f'track {st}:' + ','.join(ops) + q, ':,=<?@0123456789 '


def gen_order():
    n = r.choice([2, 3, 3, 5, 5, 7, 7, 1, 8])
    cons = []
    for _ in range(r.choice([0, 1, 2, 3, 4, 6, 8, 12, 20, 21])):
        op = r.choice(['<', '>', '+', '~', '=', '=-', '!=', '!=-'])
        aa = r.randint(1, max(1, n)); bb = r.randint(1, max(1, n))
        cons.append(f'{aa}{op}{bb}')
    q = r.choice(['', '', f'?{r.randint(1, max(1, n))}', f'?-{r.randint(1, max(1, n))}', f'@{r.randint(1, max(1, n))}'])
    return f'order {n}:' + ','.join(cons) + q, ':,<>+~=-!?@0123456789 '


def _hr(ampm):
    if ampm:
        h = r.randint(1, 12); return f'{h}{r.choice(["am", "pm"])}'
    return str(r.randint(0, 99 if r.random() < 0.2 else 24))


def gen_interval():
    ampm = r.random() < 0.5
    win = f'{_hr(ampm)}-{_hr(ampm)}'
    busy = ', '.join(f'{_hr(ampm)}-{_hr(ampm)}' for _ in range(r.choice([1, 1, 2, 3, 4, 6, 9])))
    return f'interval {win} busy {busy}', '0123456789-, apm'


def gen_walk():
    cmds = []
    for _ in range(r.choice([1, 2, 3, 5, 8, 12, 24, 25])):
        k = r.random()
        if k < 0.3: cmds.append('turn ' + r.choice(['left', 'right', 'around']))
        else: cmds.append(r.choice(['forward', 'backward', 'left', 'right']) + f' {r.randint(0, 99 if r.random() < 0.3 else 9)}')
    return 'walk ' + ', '.join(cmds), '0123456789, '


def gen_truth():
    nv = r.choice([2, 3, 4, 5, 7, 12, 13])
    cl = []
    for _ in range(r.choice([1, 2, 3, 4, 5, 8, 12])):
        k = r.randint(1, nv)
        if r.random() < 0.3: cl.append(f'{k} {r.choice(["true", "false"])}')
        else: cl.append(f'{k} says {r.randint(1, nv)} {r.choice(["true", "false"])}')
    return 'truth ' + '; '.join(cl), '0123456789; '


GENS = [gen_track, gen_order, gen_interval, gen_walk, gen_truth]


def synth_call():
    g = r.choice(GENS)
    call, alpha = g()
    k = r.random()
    if k < 0.25: call = mutate(call, alpha)
    elif k < 0.29: call = call.replace(' ', '', 1)                               # name glued to the arguments
    elif k < 0.32: call = r.choice(['track', 'order', 'walk', 'truth', 'interval', 'calc', 'bool']) + call[call.index(' '):]
    head = r.choice(CTX_L)
    pre = r.choice(['', '', CS + 'track 12:12' + CE + OS_ + '21' + OE_ + '\n', CS]) if r.random() < 0.15 else ''
    tail = CE if r.random() > 0.03 else ''
    return [('t', head + pre + CS + call + tail), ('f', OS_ + '1' + OE_), ('t', r.choice(CTX_R))]


def num(nd=None, frac=0):
    nd = nd or r.choice([1, 1, 2, 2, 3, 4, 6, 9, 13, 15])
    s = str(r.randrange(1, 10)) + ''.join(str(r.randrange(10)) for _ in range(nd - 1))
    if frac: s += '.' + ''.join(str(r.randrange(10)) for _ in range(frac))
    return s


def arith(depth=0):
    terms = []
    for _ in range(r.choice([1, 2, 2, 3, 4])):
        if depth < 5 and r.random() < 0.3: t = '(' + arith(depth + 1) + ')'
        else: t = num(frac=r.choice([0] * 8 + [1, 2]))
        if r.random() < 0.15: t = '-' + t
        terms.append(t)
    sp = r.random() < 0.8
    out = terms[0]
    for t in terms[1:]:
        o = r.choice(['+', '-', '*', '*', 'x', '×', '/'] if r.random() < 0.2 else ['+', '-', '*'])
        out += (f' {o} ' if (sp or o in 'x×') else o) + t
    return out


def boolx(depth=0):
    terms = []
    for _ in range(r.choice([1, 2, 2, 3])):
        if depth < 4 and r.random() < 0.3: t = '(' + boolx(depth + 1) + ')'
        else: t = r.choice(['True', 'False'])
        for _ in range(r.choice([0, 0, 0, 1, 2])): t = 'not ' + t
        terms.append(t)
    out = terms[0]
    for t in terms[1:]: out += r.choice([' and ', ' or ']) + t
    return out


def synth_passive():
    k = r.random()
    e = arith() if k < 0.65 else boolx()
    if r.random() < 0.15: e = mutate(e, '0123456789+-*()x. ' if k < 0.65 else '()TrueFalsnotdr ')
    lead = r.choice(['', 'So ', 'A: ', 'We have ', '\n', 'Then A + B: ', '3.5 + ', 'x - ', '1,000 - ', '2^', 'B = ', '(', 'Q: '])
    eq = r.choice([' =', ' =', '=', ' = '])
    tail = r.choice(['.', ' and more.', '\n', '. So the answer is 4.', '', ' = 7'])
    return [('t', lead + e + eq), ('f', ' 12'), ('t', tail)]


def gsm_tmpl(ex):
    from micromachines.calcfmt import strip_solution
    body, _ = strip_solution(ex['answer'])
    return segment('Question: ' + ex['question'] + '\nAnswer: ' + body + '\n####')


def ltext(p): return [json.loads(l) for l in open(p)]


D = os.path.join(REPO, 'bbh_generic', 'integrate', 'data')
SETS = {}
want = a.sets.split(',')
if 'union' in want:
    SETS['union'] = [segment(x['prompt'] + x['completion']) for f in ('train_union_v2', 'multi_v2', 'c_passive_v2') for x in ltext(f'{D}/{f}.jsonl')]
if 'nocall' in want:
    mp = os.path.join(REPO, 'rl', 'library', 'mixed', 'train.jsonl')       # made by mixed_data.py (run_seed.sh runs it in
    if not os.path.exists(mp): mp = os.path.join(REPO, 'checks', 'seeds3', 'code', 'rl', 'library', 'mixed', 'train.jsonl')   # the seeds3 tree)
    mx = ltext(mp); r.shuffle(mx)
    SETS['nocall'] = [segment(x['prompt'] + x['completion']) for x in ltext(f'{D}/nocall_v2.jsonl')] + \
                     [segment(x['user']) for x in mx[:a.n_mixed]]
if 'calls' in want: SETS['calls'] = [synth_call() for _ in range(a.n_calls)]
if 'passive' in want: SETS['passive'] = [synth_passive() for _ in range(a.n_passive)]
if 'gsm' in want:
    g = ltext(os.path.join(REPO, 'data', 'gsm8k', 'train.jsonl')); r.shuffle(g)
    SETS['gsm'] = [gsm_tmpl(x) for x in g[:a.n_gsm]]


def tok_tmpl(pieces):
    return [(k, enc(s)) for k, s in pieces if s]


SKIPTOK = set(enc(' ') + enc(' $')) | {enc(str(d))[0] for d in range(10)} | set(enc('-'))


class GraphAll:
    """Speed only (as integ.GraphStep): one CUDA graph steps every tool for a fixed batch; out (B, n_tools) = the output
    index each tool fires (-1 silent). Same kernels, same inputs as the eager step_sym."""
    def __init__(self, B):
        self.names = list(NETS)
        self.st = {n: tuple(t.clone() for t in NETS[n].state) for n in self.names}
        self.ids = torch.zeros(B, dtype=torch.long, device=dev)
        saved = {n: tuple(t.clone() for t in NETS[n].state) for n in self.names}
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2): self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g), torch.no_grad():
            self.out = self._body()
        for n in self.names:
            for t, v in zip(self.st[n], saved[n]): t.copy_(v)

    def _body(self):
        emb = E0[self.ids]; outs = []
        for n in self.names:
            M = NETS[n]; M.state = self.st[n]
            e = M.step_sym(M.symbols(emb))[:, 0]
            for t, v in zip(self.st[n], M.state): t.copy_(v)
            outs.append(torch.where(e.abs().sum(-1) > 0, e.argmax(-1), torch.full_like(e[:, 0], -1, dtype=torch.long)))
        return torch.stack(outs, 1)

    @torch.no_grad()
    def step(self, ids):
        self.ids.copy_(ids); self.g.replay()
        return self.out


@torch.no_grad()
def forced_decode(tmpls, prime):
    """All tools stepped together; a firing tool's token is appended; a burst's end skips the template's answer."""
    B = len(tmpls)
    x = E0[torch.tensor(prime, device=dev)][None].expand(B, -1, -1)
    for n, M in NETS.items(): M.prime_sym(M.symbols(x))
    G = GraphAll(B)
    seg = [0] * B; pos = [0] * B; out = [[] for _ in range(B)]; burst = [False] * B; done = [False] * B
    rec = [[] for _ in range(B)]                     # decode-time output of every tool at each appended token
    conflicts = 0

    def next_tmpl(b):                     # next host token of row b, or None at the end
        T = tmpls[b]
        while seg[b] < len(T) and pos[b] >= len(T[seg[b]][1]): seg[b] += 1; pos[b] = 0
        if seg[b] >= len(T): return None
        t = T[seg[b]][1][pos[b]]; pos[b] += 1
        return t
    cur = [next_tmpl(b) for b in range(B)]
    for b in range(B):
        if cur[b] is None: done[b] = True; cur[b] = enc(' ')[0]
    it = 0
    while not all(done):
        it += 1
        if it % 200 == 0: print(f'    step {it} live {B - sum(done)}', flush=True)
        fo = G.step(torch.tensor(cur, device=dev)).tolist()
        fired = {n: [fo[b][i] for b in range(B)] for i, n in enumerate(G.names)}
        for b in range(B):
            if done[b]: continue
            out[b].append(cur[b]); rec[b].append(fo[b])
            if len(out[b]) >= a.max_len: done[b] = True; continue
            hit = [(n, fired[n][b]) for n in NETS if fired[n][b] >= 0]
            toks = []
            if hit:
                if len(hit) > 1: conflicts += 1
                n, k = hit[0]
                toks = OUTTOK[n][k]
            if toks:
                cur[b] = toks[0]
                burst[b] = True
                continue
            if burst[b]:                                      # a burst just ended: skip the template's own answer
                burst[b] = False
                T = tmpls[b]
                while seg[b] < len(T) and pos[b] >= len(T[seg[b]][1]): seg[b] += 1; pos[b] = 0
                if seg[b] < len(T) and pos[b] == 0 and T[seg[b]][0] == 'f': seg[b] += 1
                elif seg[b] < len(T) and pos[b] < len(T[seg[b]][1]):
                    ids = T[seg[b]][1]
                    while pos[b] < len(ids) and ids[pos[b]] in SKIPTOK: pos[b] += 1
            t = next_tmpl(b)
            if t is None: done[b] = True; continue
            cur[b] = t
    return out, conflicts, rec


@torch.no_grad()
def teacher_e(seqs, n):
    M = NETS[n]; res = []
    if n in SLOW: M.stack1 = SLOW[n]
    for s in seqs:
        sym = M.symbols(E0[torch.tensor(s, device=dev)][None])
        e, _ = M.emit_sym(sym)
        e = e[0]
        assert ((e != 0).sum(-1) <= 1).all() and ((e == 0) | (e == 1)).all(), f'{n}: e is not one-hot'
        res.append(torch.where(e.abs().sum(-1) > 0, e.argmax(-1) + 1, torch.zeros(len(s), dtype=torch.long, device=dev)).tolist())
    return res


for n in TOOLS:
    for o, t in zip(SPECS[n]['out'], OUTTOK[n]):
        assert len(t) <= 1, (n, o, t)                     # every write is one token (or none)
prime = enc('\n\n')
for name, temps in SETS.items():
    t0 = time.time()
    temps = [tok_tmpl(p) for p in temps]
    seqs, nconf, recs = [], 0, []
    for i in range(0, len(temps), a.B):
        s_, c_, r_ = forced_decode(temps[i:i + a.B], prime); seqs += s_; nconf += c_; recs += r_
    seqs = [prime + s for s in seqs]
    print(f'  decoded {len(seqs)} ({time.time() - t0:.0f} s)', flush=True)
    E = {n: teacher_e(seqs, n) for n in TOOLS}
    for n in SLOW: NETS[n].stack1 = DenseStack(SLOW[n])
    with open(os.path.join(a.out, f'streams_{name}.jsonl'), 'w') as f:
        for i, s in enumerate(seqs): f.write(json.dumps({'ids': s, 'e': {n: E[n][i] for n in TOOLS}}) + '\n')
    fires = {n: sum(sum(1 for v in e if v) for e in E[n]) for n in TOOLS}
    # decode path (graph, DenseStack for the deep stacks, as the RL engine) vs teacher-forced reference, every position
    dmis = {n: sum(int(rc[j][k] + 1 != E[n][i][len(prime) + j]) for i, rc in enumerate(recs) for j in range(len(rc)))
            for k, n in enumerate(TOOLS)}
    print(f'  decode-vs-reference mismatches per tool: {dmis}', flush=True)
    print(f'{name}: streams {len(seqs)} tokens {sum(map(len, seqs))} conflicts {nconf} nonzero e {fires} ({time.time() - t0:.0f} s)', flush=True)
    print('  example:', repr(tok.decode(seqs[min(3, len(seqs) - 1)][-300:]))[:500], flush=True)
