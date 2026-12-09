"""SFT data for the latent CPU port (SPEC.md) and the Python-tool baseline: the same items, the same programs.

For every item we write a slot program (calls of K slots, M data words) from the item's structure, run it with vm_ref
(the normative semantics; the CPU program must agree) and keep the item only if the result gives the gold answer. The
same program is rendered as plain Python for the Python-tool arm and run with CPython; kept only if that is right too.

Item: {id, kind, task, user, gold, comp_port, comp_py, calls, py, py_out, ok}
  calls[c] = {slots: [[op, a, b]] * K, data: [{t, spans, cpu, v, cat}] * <= M, res}
     t: COPY / LATENT / ENTITY ; spans: char spans [s, e) in `user` that are valid pointer targets (all equivalent);
     cpu: (unused now) a read of the trigger's own state; cat: literal / word / entity ; v: value * 10^6 (ENTITY: 0)
     data words are in text order; resp: the call's result as text (an entity's name).
  probe (GSM): [{v, cat: computed | computed_deep}] intermediate results, a read-only probe at the first call; the
     programs never read them (they compute everything from literal / word values in the text).
  comp_port (variant b): per call '<tool_call></tool_call><tool_response>RESP</tool_response>', then the answer line;
  comp_lat (variant a): only '<tool_call></tool_call>' per call; comp_py: a <tool_call> python block.
Families not expressible with the generic ops (order3/5/7) get their generator's CoT text and no call.
Usage: python3 gen_sft.py OUTDIR   (pure Python; needs the repo's data/ and bbh_generic/)"""
import os, sys, re, json, random, ast, subprocess, zlib
from decimal import Decimal
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import vm_ref as V
G = os.path.join(REPO, 'bbh_generic')
for p in ('teamA', 'teamB', 'teamC'): sys.path.insert(0, os.path.join(G, p))
CPU = '<tool_call></tool_call>'                              # the port's trigger: the engine forces </tool_call>
FIN = "Think step by step, then finish with a line of the form 'The answer is X.'"
K, M = V.K, V.M
OP = V.OP


def sc(x):
    """number (str / int / float / Decimal) -> scaled int; None if not exact at 6 decimals"""
    d = Decimal(str(x).replace(',', '')) * V.SCALE
    return int(d) if d == int(d) else None


def C(n):
    return 24 + V.CONSTS.index(n)


# ------------------------------------------------------------------ program builder
class Prog:
    """Flat program: slots reference ('D', key) data, ('S', i) earlier flat slot, ('C', n) constant, ('R', c) an
    earlier call's result. pack() cuts it into calls."""
    def __init__(self):
        self.slots, self.dw, self.cuts = [], {}, []

    def data(self, t, spans=(), cpu=False, v=0, cat='literal'):
        key = (t, tuple(map(tuple, spans)), cpu, v)
        self.dw.setdefault(key, dict(t=t, spans=[list(s) for s in spans], cpu=cpu, v=v, cat=cat))
        return ('D', key)

    def op(self, name, a, b=('C', 0)):
        self.slots.append((OP[name], a, b)); return ('S', len(self.slots) - 1)

    def cut(self):                                     # force a call boundary after the current slot
        self.cuts.append(len(self.slots))

    def pack(self, final):
        """-> list of calls {slots, data} or None. Ends with OUT(final). Cuts: forced ones, else greedy where only one
        value (the call's OUT) crosses the boundary; memory is shared, so calls with no crossing value are fine."""
        n = len(self.slots)
        uses = {}
        for i, (_, a, b) in enumerate(self.slots):
            for s in (a, b):
                if s[0] == 'S': uses.setdefault(s[1], []).append(i)
        calls, start = [], 0
        while start < n:
            best = None
            for end in range(start + 1, n + 1):
                seg = self.slots[start:end]
                last = end == n
                nsl = len(seg) + (1 if (last or self._crossing(start, end, uses)) else 0)
                dws = {s for _, a, b in seg for s in (a, b) if s[0] == 'D'}
                if nsl > K or len(dws) > M: break
                cr = self._crossing(start, end, uses)
                if cr is None: continue                        # more than one value crosses
                if any(c > start and c < end for c in self.cuts): break
                best = (end, cr)
                if end in self.cuts: break
            if best is None: return None
            end, cr = best
            calls.append((start, end, (cr or None) if end < n else final))
            start = end
        out, rmap = [], {}
        for ci, (s, e, o) in enumerate(calls):
            dlist, dmap, sl = [], {}, []

            def src(x):
                if x[0] == 'C': return C(x[1])
                if x[0] == 'R': return 16 + x[1]
                if x[0] == 'D':
                    if x[1] not in dmap: dmap[x[1]] = len(dlist); dlist.append(self.dw[x[1]])
                    return dmap[x[1]]
                i = x[1]
                if s <= i < e: return 8 + i - s
                return 16 + rmap[i]
            for op, a, b in self.slots[s:e]: sl.append([op, src(a), src(b)])
            if o is not None:
                sl.append([OP['OUT'], src(o), C(0)])
                if o[0] == 'S': rmap[o[1]] = ci
            if len(sl) > K or len(dlist) > M: return None
            # data words in text order (the pointer of word m is the m-th number in the text, not the m-th operand)
            order = sorted(range(len(dlist)), key=lambda j: (dlist[j]['cpu'], dlist[j]['spans'][0][0] if dlist[j]['spans'] else 0))
            inv = {old: new for new, old in enumerate(order)}
            dlist = [dlist[j] for j in order]
            sl = [[op, inv[a] if a < 8 else a, inv[b] if b < 8 else b] for op, a, b in sl]
            sl += [[0, C(0), C(0)]] * (K - len(sl))
            out.append(dict(slots=sl, data=dlist))
        return out

    def _crossing(self, start, end, uses):
        """the single flat slot in [start, end) used at >= end (('S', i)), () if none, None if several"""
        cr = [i for i in range(start, end) if any(u >= end for u in uses.get(i, []))]
        if len(cr) > 1: return None
        return ('S', cr[0]) if cr else ()


def run(calls, user):
    st = V.State(); res = None
    for c in calls:
        data = []
        for d in c['data']:
            pos = -2 if d['cpu'] else (d['spans'][0][0] if d['spans'] else -1)
            data.append((d['v'], pos if d['t'] == 'ENTITY' else -1))
        data += [V.ZERO] * (M - len(data))
        res = V.run_call(st, [tuple(x) for x in c['slots']], data)
        c['res'] = None if res == V.ERR else [res[0], res[1]]
    return res


def run_py(code, timeout=5):
    try:
        p = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return None


def pyblock(code, out):
    return f'<tool_call>\n{code}\n</tool_call><tool_response>{out}</tool_response>'


# ------------------------------------------------------------------ numbers in text
NUMRE = re.compile(r'(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d])|(?<![\w\d])\.\d+(?![\d])')
WORDV = {'half': [2, 0.5], 'halves': [2], 'twice': [2], 'double': [2], 'doubles': [2], 'triple': [3], 'thrice': [3],
         'dozen': [12], 'dozens': [12], 'quarter': [4, 0.25], 'third': [3], 'pair': [2], 'once': [1],
         'hundred': [100], 'thousand': [1000], 'percent': [100]}
for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
                      'sixteen seventeen eighteen nineteen twenty'.split()): WORDV[w] = [i]
for i, w in enumerate('thirty forty fifty sixty seventy eighty ninety'.split()): WORDV[w] = [30 + 10 * i]
WORDV.update({'a': [1], 'an': [1]})
WORDRE = re.compile(r'\b(' + '|'.join(sorted((w for w in WORDV if len(w) > 2), key=len, reverse=True)) + r')\b', re.I)


def literals(q):
    """-> {scaled value: [spans]} of the numbers written in digits"""
    out = {}
    for m in NUMRE.finditer(q):
        v = sc(m.group().replace(',', ''))
        if v is not None: out.setdefault(v, []).append([m.start(), m.end()])
    return out


def words(q):
    out = {}
    for m in WORDRE.finditer(q):
        for x in WORDV[m.group().lower()]:
            out.setdefault(sc(x), []).append([m.start(), m.end()])
    return out


# ------------------------------------------------------------------ GSM
ANN = re.compile(r'<<([^<>=]+)=([^<>]+)>>')
PYOP = {'ADD': '+', 'SUB': '-', 'MUL': '*', 'DIV': '/', 'MOD': '%'}


def gsm_item(q, sol, gold, rng, p_computed=0.0, scaled=None):
    """q: question; sol: GSM8K solution with annotations (of the ORIGINAL problem); scaled: (old, new) if q is the
    scaled copy (values of the original solution are re-executed on the new number by the program itself)."""
    anns = ANN.findall(sol)
    if not anns: return None, 'noann'
    qq = q
    lit, wds = literals(qq), words(qq)
    if scaled:                                        # resolve operands against the ORIGINAL number for the scaled one
        old, new = sc(scaled[0]), sc(scaled[1])
        if new in lit: lit[old] = lit[new]
    P = Prog(); res = {}                              # annotation result value -> source
    pylines, pyval = [], {}                           # python rendering
    cats = []

    def operand(node):
        if isinstance(node, ast.Constant):
            v = sc(node.value) if not isinstance(node.value, str) else None
            if v is None: raise ValueError('const')
            if v in res:
                if v in lit: raise ValueError('ambig')         # a coinciding constant / word: the dependency wins
                return res[v]
            if v in lit: cats.append('literal'); return P.data('COPY', lit[v], v=v if not scaled or v != sc(scaled[0]) else sc(scaled[1]), cat='literal')
            if v in wds: cats.append('word'); return P.data('LATENT', wds[v], v=v, cat='word')
            if v % V.SCALE == 0 and v // V.SCALE in V.CONSTS: cats.append('const'); return ('C', v // V.SCALE)
            raise ValueError('internal')                  # programs read text-anchored values only (no world constants)
        if isinstance(node, ast.BinOp):
            nm = {ast.Add: 'ADD', ast.Sub: 'SUB', ast.Mult: 'MUL', ast.Div: 'DIV', ast.Mod: 'MOD'}.get(type(node.op))
            if nm is None: raise ValueError('op')
            a = operand(node.left); b = operand(node.right)
            return P.op(nm, a, b)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return P.op('SUB', ('C', 0), operand(node.operand))
        raise ValueError('node')
    final = None
    probe = []                                        # every intermediate result: a read-only probe at the first call
    for j, (e, r) in enumerate(anns):
        e2 = e.replace(',', '').replace('x', '*').replace('×', '*').replace('÷', '/').replace('$', '').strip()
        e2 = re.sub(r'(\d+(?:\.\d+)?)%', r'(\1/100)', e2)
        try:
            node = ast.parse(e2, mode='eval').body
            rv = sc(r.replace(',', '').replace('$', '').strip().rstrip('.').rstrip('%'))
        except Exception:
            return None, 'parse'
        if rv is None: return None, 'res'
        simple = (isinstance(node, ast.BinOp) and all(isinstance(x, ast.Constant) for x in (node.left, node.right))
                  and type(node.op) in (ast.Add, ast.Sub, ast.Mult))
        if j < len(anns) - 1 and not scaled:
            one = simple and all(not isinstance(x.value, str) and sc(x.value) not in res for x in (node.left, node.right))
            probe.append(dict(v=rv, cat='computed' if one else 'computed_deep'))
        if (j < len(anns) - 1 and simple and 0 <= rv < 1000 * V.SCALE and rv % V.SCALE == 0 and not scaled
                and rng.random() < p_computed and all(sc(x.value) not in res for x in (node.left, node.right))):
            res[rv] = P.data('LATENT', (), cpu=True, v=rv, cat='computed'); cats.append('computed'); final = res[rv]
            continue
        try:
            n0 = len(P.slots); s = operand(node)
        except (ValueError, ZeroDivisionError) as ex:
            return None, str(ex) if str(ex) in ('ambig', 'internal') else 'operand'
        if s[0] != 'S': s = P.op('ADD', s, ('C', 0))   # an annotation that is a bare number
        res[rv] = s; final = s
    if final is None or final[0] != 'S':
        final = P.op('ADD', final, ('C', 0)) if final else None
    calls = P.pack(final)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR: return None, 'err'
    g = sc(gold)
    if g is None or w[0] != g: return None, 'wrong'
    # python rendering: the same flat program
    names = {}

    def pysrc(x):
        if x[0] == 'C': return str(x[1])
        if x[0] == 'S': return names[x[1]]
        d = P.dw[x[1]]
        if d['t'] == 'COPY': return q[d['spans'][0][0]:d['spans'][0][1]].replace(',', '')
        return V.fmt((d['v'], -1))
    for i, (op, a, b) in enumerate(P.slots):
        names[i] = f'x{i + 1}'
        nm = V.OPS[op]
        pylines.append(f'{names[i]} = {pysrc(a)} {PYOP[nm]} {pysrc(b)}')
    pylines.append(f'print({names[final[1]]})')
    return dict(calls=calls, py='\n'.join(pylines), cats=cats, ans=V.fmt(w), probe=probe), None


# ------------------------------------------------------------------ BBH families
def ans_line(x):
    return f'The answer is {x}.'


def item_arith(q, gold):
    expr = q.rsplit('=', 1)[0].strip()
    toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r'\d+', q)]
    k = iter(toks)
    P = Prog()

    def comp(node):
        """-> (src, neg): value = (-1 if neg) * src"""
        if isinstance(node, ast.Constant):
            t, s, e = next(k)
            assert int(t) == node.value
            return P.data('COPY', [[s, e]], v=sc(t), cat='literal'), False
        if isinstance(node, ast.UnaryOp):
            x, n = comp(node.operand); return x, not n
        a, na = comp(node.left); b, nb = comp(node.right)
        if isinstance(node.op, ast.Mult): return P.op('MUL', a, b), na != nb
        if isinstance(node.op, ast.Sub): nb = not nb
        if na == nb: return P.op('ADD', a, b), na
        return (P.op('SUB', a, b), na) if not na else (P.op('SUB', b, a), False)
    acc, n = comp(ast.parse(expr, mode='eval').body)
    if acc[0] == 'D': acc = P.op('ADD', acc, ('C', 0))
    if n: acc = P.op('SUB', ('C', 0), acc)
    calls = P.pack(acc)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR or w[0] != sc(gold): return None, 'wrong'
    return dict(calls=calls, py=f'print({expr})', ans=gold), None


def item_bool(q, gold):
    expr = q.rsplit(' is', 1)[0].strip()
    P = Prog()

    def comp(node):
        if isinstance(node, ast.Constant): return ('C', int(node.value))
        if isinstance(node, ast.UnaryOp): return P.op('NOT', comp(node.operand))
        if isinstance(node, ast.BoolOp):
            vs = [comp(v) for v in node.values]; acc = vs[0]
            for v in vs[1:]: acc = P.op('AND' if isinstance(node.op, ast.And) else 'OR', acc, v)
            return acc
        raise ValueError
    s = comp(ast.parse(expr, mode='eval').body)
    if s[0] == 'C': s = P.op('ADD', s, ('C', 0))
    calls = P.pack(s)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR or str(bool(w[0])) != gold: return None, 'wrong'
    return dict(calls=calls, py=f'print({expr})', ans=gold), None


def item_count(q, gold):
    import gen_tasks as GT
    qs = q.split('. ')
    cat = None
    for c in list(GT.CATS) + ['items', 'things', 'objects']:
        if re.search(r'\b' + c + r'\b', qs[-1]): cat = c
    if cat is None: return None, 'cat'
    inc = None if cat in ('items', 'things', 'objects') else {w for pair in GT.CATS[cat] for w in pair}
    P = Prog(); terms = []; pyl = []
    lst = qs[0].split(', and my neighbor')[0]
    for m in re.finditer(r'\b(a|an|two|three|four|five) ([a-z]+(?: [a-z]+)?)(?=,|\.| and|$)', lst):
        nw, name = m.group(1), m.group(2)
        if inc is not None and name not in inc: continue
        v = WORDV[nw][0]
        terms.append(P.data('LATENT', [[m.start(1), m.end(1)]], v=sc(v), cat='word')); pyl.append(str(v))
    if not terms: return None, 'none'
    acc = terms[0] if len(terms) > 1 else P.op('ADD', terms[0], ('C', 0))
    for t in terms[1:]: acc = P.op('ADD', acc, t)
    calls = P.pack(acc)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR or w[0] != sc(gold): return None, 'wrong'
    return dict(calls=calls, py='print(' + ' + '.join(pyl) + ')', ans=gold), None


def item_navigate(x):
    q, call, gold = x['question'], x['call'], x['target']
    moves = [m.strip() for m in call[len('walk '):].split(',')]
    nums = [(m.group(), m.start(), m.end()) for m in re.finditer(r'\d+', q)]
    hd = (0, 1); terms = {'x': [], 'y': []}; k = 0; pyl = ['x = y = 0']
    rot = {'left': lambda d: (-d[1], d[0]), 'right': lambda d: (d[1], -d[0]), 'around': lambda d: (-d[0], -d[1])}
    always = 'Always face forward' in q
    for mv in moves:
        if mv.startswith('turn'):
            hd = rot[mv.split()[1]](hd); continue
        d, n = mv.split()
        t, s, e = nums[k]; k += 1
        if int(t) != int(n): return None, 'align'
        base = {'forward': (0, 1), 'backward': (0, -1), 'left': (-1, 0), 'right': (1, 0)}[d]
        if not always:
            if d == 'forward': base = hd
            elif d == 'backward': base = (-hd[0], -hd[1])
            elif d in ('left', 'right'): base = rot[d](hd)
        ax, sg = ('x', base[0]) if base[0] else ('y', base[1])
        terms[ax].append((s, e, sg, int(t))); pyl.append(f'{ax} {"+" if sg > 0 else "-"}= {t}')
    P = Prog(); outs = []
    for ax in ('x', 'y'):
        if not terms[ax]: continue
        acc, neg = None, False
        for s, e, sg, v in terms[ax]:
            d = P.data('COPY', [[s, e]], v=sc(v), cat='literal'); n = sg < 0
            if acc is None: acc, neg = d, n; continue
            if neg == n: acc = P.op('ADD', acc, d)
            elif not neg: acc = P.op('SUB', acc, d)
            else: acc, neg = P.op('SUB', d, acc), False
        outs.append(P.op('EQ', acc, ('C', 0)))
    fin = outs[0] if len(outs) == 1 else P.op('AND', outs[0], outs[1])
    calls = P.pack(fin)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR or ('Yes' if w[0] else 'No') != gold: return None, 'wrong'
    pyl.append("print('Yes' if x == 0 and y == 0 else 'No')")
    return dict(calls=calls, py='\n'.join(pyl), ans=gold), None


def item_lies(x):
    q, call, gold = x['question'], x['call'], x['target']
    parts = [p.strip() for p in call[len('truth '):].split(';')]
    P = Prog()
    acc = ('C', 1 if parts[0].endswith('true') else 0); pyl = [f't = {parts[0].endswith("true")}']
    for p in parts[1:]:
        if p.endswith('true'): acc = P.op('EQ', acc, ('C', 1)); pyl.append('t = t == True')
        else: acc = P.op('NOT', acc); pyl.append('t = not t')
    if acc[0] == 'C': acc = P.op('ADD', acc, ('C', 0))
    calls = P.pack(acc)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR or ('Yes' if w[0] else 'No') != gold: return None, 'wrong'
    pyl.append("print('Yes' if t else 'No')")
    return dict(calls=calls, py='\n'.join(pyl), ans=gold), None


H24 = lambda t: (int(t[:-2]) % 12) + (12 if t.endswith('pm') else 0)


def item_temporal(x):
    """free interval: memory holds busy starts + closing time; a generic loop scans the candidate starts (busy ends +
    wake-up) and outputs the first one that is not a busy start (FIND misses it). Times are LATENT reads (13 = '1pm')."""
    q, call, gold = x['question'], x['call'], x['target']
    m = re.match(r'interval (\S+)-(\S+) busy (.*)', call)
    wake, close = H24(m.group(1)), H24(m.group(2))
    busy = [tuple(H24(t) for t in b.split('-')) for b in m.group(3).split(', ')]
    tm = {}
    body = q.split('\nOptions:')[0]
    for mm in re.finditer(r'\b(\d{1,2})(am|pm)\b', body):
        tm.setdefault(sc(H24(mm.group())), []).append([mm.start(), mm.end()])
    starts = [b[0] for b in busy] + [close]
    cands = [wake] + [b[1] for b in busy]
    ns, nc = len(starts), len(cands)
    if ns + nc + 1 > V.MEMN or ns > 8 or nc > 7: return None, 'size'
    T = lambda h: P.data('LATENT', tm.get(sc(h), []), v=sc(h), cat='word')
    P = Prog()
    if any(sc(h) not in tm for h in starts + cands): return None, 'span'
    for i, h in enumerate(starts): P.op('ST', ('C', i), T(h))
    P.cut()
    for i, h in enumerate(cands): P.op('ST', ('C', ns + i), T(h))
    P.op('ST', ('C', 15), ('C', ns))
    P.cut()
    # loop (call 3): i = MEM[15]; c = MEM[i]; f = FIND(c, 0); found = f < ns ... ns is a constant <= 8
    s0 = P.op('LD', ('C', 15))
    s1 = P.op('LD', s0)
    s2 = P.op('FIND', s1, ('C', 0))
    s3 = P.op('LT', s2, ('C', ns))
    s4 = P.op('ADD', s0, ('C', 1))
    P.op('ST', ('C', 15), s4)
    P.op('JNZ', s3, ('C', 0))
    calls = P.pack(None)
    if calls is None: return None, 'size'
    calls[-1]['slots'][7] = [OP['OUT'], 8 + 1, C(0)]
    w = run(calls, q)
    if w == V.ERR: return None, 'err'
    free = w[0] // V.SCALE
    opts = re.findall(r'\(([A-D])\) (\d{1,2}(?:am|pm)) to', x['question'])
    let = [L for L, t in opts if H24(t) == free]
    if let != [gold.strip('()')]: return None, 'wrong'
    py = (f'busy = {busy}\nt, close = {wake}, {close}\nstarts = {{s for s, e in busy}}\n'
          'for s, e in sorted(busy):\n    if t not in starts: break\n    t = max(t, e)\nprint(t)')
    return dict(calls=calls, py=py, ans=gold), None


def item_track(x):
    import gen_track as GTR
    q, call, gold = x['input'], x['gold_call'], x['target']
    m = re.match(r'track (\d+):([\d,]*)\?(\d+)', call)
    n = len(m.group(1)); swaps = [(int(p[0]) - 1, int(p[1]) - 1) for p in m.group(2).split(',') if p]; ask = int(m.group(3)) - 1
    sol = x['solution']
    sv = re.search(r'Start values: (.*)\.\n', sol).group(1)
    vals = re.findall(r'\d+ = (.*?)(?:, (?=\d+ = )|$)', sv)
    first = q.split('\n')[0]
    P = Prog(); spans = []; pos = 0
    head = first.split(': ', 1)
    off = len(head[0]) + 2
    for i, v in enumerate(vals):
        j = first.find(v, off if not spans else spans[-1][1])
        if j < 0: return None, 'span'
        spans.append([j, j + len(v)])
    for i, sp in enumerate(spans): P.op('ST', ('C', i), P.data('ENTITY', [sp], cat='entity'))
    P.cut()
    for a, b in swaps: P.op('SWAP', ('C', a), ('C', b))
    r = P.op('LD', ('C', ask))
    calls = P.pack(r)
    if calls is None: return None, 'size'
    w = run(calls, q)
    if w == V.ERR: return None, 'err'
    got = [i for i, sp in enumerate(spans) if sp[0] == w[1]]
    opts = dict(re.findall(r'\(([A-G])\) (.*)', q))
    if not got or not opts.get(gold.strip('()'), '').endswith(vals[got[0]].split(' ', 1)[-1]): return None, 'wrong'
    py = (f'items = {vals}\nfor a, b in {swaps}:\n    items[a], items[b] = items[b], items[a]\nprint(items[{ask}])')
    return dict(calls=calls, py=py, ans=gold), None


# ------------------------------------------------------------------ assembly
def finish(it, user, body):
    """completions for both arms"""
    if body is None: return None
    for c in it['calls']:                                         # what the CPU returned, as text (variant b writes it)
        r = c['res']
        if r is None: c['resp'] = 'ERR'
        elif r[1] >= 0:
            sp = [d['spans'][0] for d in c['data'] + [d for cc in it['calls'] for d in cc['data']] if d['t'] == 'ENTITY' and d['spans'][0][0] == r[1]]
            c['resp'] = user[sp[0][0]:sp[0][1]]
        else: c['resp'] = V.fmt((r[0], -1))
    it['comp_lat'] = CPU * len(it['calls']) + '\n' + ans_line(it['ans'])
    it['comp_port'] = ''.join(f"{CPU}<tool_response>{c['resp']}</tool_response>" for c in it['calls']) + '\n' + ans_line(it['ans'])
    out = run_py(it['py'])
    it['py_out'] = out
    it['comp_py'] = pyblock(it['py'], out if out is not None else '') + '\n' + ans_line(it['ans'])
    return it


def py_ok(it, kind):
    o = it.get('py_out')
    if o is None: return False
    a = str(it['ans'])
    if kind in ('gsm', 'multistep_arithmetic_two', 'object_counting'):
        try: return abs(float(o) - float(a)) <= 1e-6 * max(1, abs(float(a)))
        except ValueError: return False
    if kind == 'track': return True                                   # prints the item; the letter is the model's
    if kind == 'temporal': return True
    return o == a


def bbh_items(seed, n_per):
    """our own draws from the teams' generators (seed differs from the RL pool's 100/101/102)"""
    import gen_track, gen_order, gens, gen_tasks as GT
    r = random.Random(f'port5-{seed}'); out = []; stats = {}
    for nn in (3, 5, 7):
        for _ in range(n_per):
            x = gen_track.make(r, nn, 'test', 'bbh')
            it, why = item_track(x); stats.setdefault(f'track{nn}', []).append(why)
            if it: out.append(dict(it, task=f'track{nn}', user=x['input'], gold=x['target']))
        for _ in range(n_per):                                        # not covered: generator CoT, no call
            x = gen_order.make(r, nn, 'test', 'bbh')
            comp = re.sub(r'So the answer is (.*?)\.?\s*$', r'The answer is \1.', x['cot'].strip())
            out.append(dict(task=f'order{nn}', user=x['input'], gold=x['target'], calls=[], comp_port=comp, comp_lat=comp, comp_py=comp,
                            py=None, py_out=None, ans=x['target'], nocall=True))
            stats.setdefault(f'order{nn}', []).append('text')
    old = gens.SEEDS['test']; gens.SEEDS['test'] = 1000 + seed
    try:
        for t, f in (('temporal', item_temporal), ('navigate', item_navigate), ('lies', item_lies)):
            for x in gens.make(t, 'test', n_per):
                it, why = f(x); stats.setdefault(t, []).append(why)
                if it: out.append(dict(it, task=t, user=x['question'], gold=x['target']))
    finally:
        gens.SEEDS['test'] = old
    for t, f in (('multistep_arithmetic_two', item_arith), ('boolean_expressions', item_bool), ('object_counting', item_count)):
        for _ in range(n_per):
            res = GT.TASKS[t](r, 'test')
            q, g = (res, str(eval(res[:-2]))) if t == 'multistep_arithmetic_two' else res
            it, why = f(q, g); stats.setdefault(t, []).append(why)
            if it: out.append(dict(it, task=t, user=q, gold=g))
    return out, stats


def main(outdir, seed=0, n_bbh=30, n_gsm=200, split='A', scaled_n=0):
    import hashlib, types
    h10 = lambda q: int(hashlib.md5(q.encode()).hexdigest(), 16) % 10
    CM = types.SimpleNamespace(   # = rl/wiring/common.py part() / gold_of() (that module needs numpy)
        part=lambda q: 'A' if h10(q) < 6 else 'B' if h10(q) < 8 else 'C',
        gold_of=lambda ans: ans.split('####')[1].strip().replace(',', ''))
    rng = random.Random(seed)
    items, stats = bbh_items(seed, n_bbh)
    for it in items: it['kind'] = 'bbh'
    tr = [json.loads(l) for l in open(f'{REPO}/data/gsm8k/train.jsonl')]
    g = [r for r in tr if CM.part(r['question']) == split]; random.Random(5 + seed).shuffle(g)
    gst = []
    ng = 0
    for r in g:                                     # the first n_gsm problems (shuffled split) that compile and check
        if ng >= n_gsm: break
        it, why = gsm_item(r['question'], r['answer'], CM.gold_of(r['answer']), rng); gst.append(why)
        if it: items.append(dict(it, kind='gsm', task='gsm', user=r['question'], gold=CM.gold_of(r['answer']))); ng += 1
    stats['gsm'] = gst
    if scaled_n:
        sst = []
        for l in open(f'{REPO}/data/gsm8k/train_scaled.jsonl'):
            r = json.loads(l)
            if CM.part(tr[r['src']]['question']) != split: continue
            it, why = gsm_item(r['question'], r['orig_answer'], CM.gold_of(r['answer']), rng, scaled=r['scaled']); sst.append(why)
            if it: items.append(dict(it, kind='gsm_scaled', task='gsm', user=r['question'], gold=CM.gold_of(r['answer'])))
            if sum(1 for x in sst if x is None) >= scaled_n: break
        stats['gsm_scaled'] = sst
    keep = []
    for it in items:
        if it.get('nocall'): keep.append(it); continue
        finish(it, it['user'], True)
        if py_ok(it, it['task'] if it['task'] in ('gsm', 'multistep_arithmetic_two', 'object_counting', 'temporal') else
                 ('track' if it['task'].startswith('track') else it['task'])):
            keep.append(it)
        else:
            stats.setdefault('py_fail', []).append(it['task'])
    for j, it in enumerate(keep): it['id'] = f'p5{split}{seed}-{j}'; it['user'] = it['user'] + '\n' + FIN
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'items.jsonl'), 'w') as f:
        for it in keep: f.write(json.dumps(it) + '\n')
    summ = {k: {str(w): v.count(w) for w in set(v)} for k, v in stats.items()}
    json.dump(summ, open(os.path.join(outdir, 'stats.json'), 'w'), indent=1)
    return keep, summ


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_bbh', type=int, default=30); ap.add_argument('--n_gsm', type=int, default=200)
    ap.add_argument('--split', default='A'); ap.add_argument('--scaled_n', type=int, default=0)
    a = ap.parse_args()
    keep, summ = main(a.out, a.seed, a.n_bbh, a.n_gsm, a.split, a.scaled_n)
    from collections import Counter
    print('kept', len(keep), Counter(it['task'] for it in keep))
    for k, v in summ.items(): print(k, v)
