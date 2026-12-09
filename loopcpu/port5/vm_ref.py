"""Plain-Python reference of the latent-port slot language (loopcpu/port5/SPEC.md). Normative: the CPU program
loopcpu/progs/slotvm.py must give the same result words.

    st = State(); w = run_call(st, slots, data)     # slots: list of K (op, a, b); data: list of M words (v, pos)
Operand codes: 0..7 D, 8..15 S, 16..23 R, 24..43 constants CONSTS.  Words: (v, pos) with v = value * 10^6, or ERR.
"""
K, M, MEMN, NCALL, BUDGET = 8, 8, 16, 8, 256
SCALE = 10 ** 6
LIM = 10 ** 18 * SCALE
CONSTS = list(range(16)) + [24, 60, 100, 1000]
NSRC = 24 + len(CONSTS)
OPS = ['NOP', 'ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'MIN', 'MAX', 'EQ', 'LT', 'AND', 'OR', 'NOT', 'LD', 'ST', 'SWAP',
       'FIND', 'SUMR', 'SORT', 'JNZ', 'OUT']
OP = {n: i for i, n in enumerate(OPS)}
ERR = 'ERR'
ZERO = (0, -1)


def src_name(s):
    return f'D{s}' if s < 8 else f'S{s - 8}' if s < 16 else f'R{s - 16}' if s < 24 else f'C{CONSTS[s - 24]}'


def src_code(name):
    t, x = name[0], int(name[1:])
    return {'D': x, 'S': 8 + x, 'R': 16 + x}[t] if t != 'C' else 24 + CONSTS.index(x)


class State:
    def __init__(self):
        self.mem = [ZERO] * MEMN
        self.R = [ZERO] * NCALL
        self.ncall = 0


def _tz(x, y):                                   # trunc(x / y) toward zero, integers
    q = abs(x) // abs(y)
    return q if (x >= 0) == (y >= 0) else -q


def _idx(w, hi=MEMN - 1):
    if w == ERR or w[0] % SCALE or not 0 <= w[0] // SCALE <= hi: return None
    return w[0] // SCALE


def _num(v):
    return ERR if abs(v) >= LIM else (v, -1)


def run_call(st, slots, data, trace=None):
    """One call: slots K x (op, a, b), data M words. Returns the result word (or ERR); stores it as R[call].
    trace: optional list; gets the pc of every executed slot (the continuous CPU replays this control flow)."""
    S = [ZERO] * K
    out = None
    data = [ERR if w != ERR and abs(w[0]) >= LIM else w for w in data]     # unrepresentable reads -> ERR
    pc, n = 0, 0

    def src(s):
        if s < 8: return data[s]
        if s < 16: return S[s - 8]
        if s < 24: return st.R[s - 16]
        if s < NSRC: return (CONSTS[s - 24] * SCALE, -1)
        return ERR
    while pc < K:
        n += 1
        if n > BUDGET: out = ERR; break
        if trace is not None: trace.append(pc)
        op, a_, b_ = slots[pc]
        a, b = src(a_), src(b_)
        nxt = pc + 1
        if op == 0: pc = nxt; continue
        if a == ERR or (b == ERR and op not in (12, 13, 20)): r = ERR
        elif op == 1: r = _num(a[0] + b[0])
        elif op == 2: r = _num(a[0] - b[0])
        elif op == 3: r = _num(_tz(a[0] * b[0], SCALE))
        elif op == 4: r = ERR if b[0] == 0 else _num(_tz(a[0] * SCALE, b[0]))
        elif op == 5: r = ERR if b[0] == 0 else _num(a[0] - b[0] * _tz(a[0], b[0]))
        elif op == 6: r = a if a[0] <= b[0] else b
        elif op == 7: r = a if a[0] >= b[0] else b
        elif op == 8: r = (SCALE * (a[0] == b[0]), -1)
        elif op == 9: r = (SCALE * (a[0] < b[0]), -1)
        elif op == 10: r = (SCALE * (a[0] != 0 and b[0] != 0), -1)
        elif op == 11: r = (SCALE * (a[0] != 0 or b[0] != 0), -1)
        elif op == 12: r = (SCALE * (a[0] == 0), -1)
        elif op == 13:
            i = _idx(a); r = ERR if i is None else st.mem[i]
        elif op == 14:
            i = _idx(a)
            if i is None: r = ERR
            else: st.mem[i] = b; r = b
        elif op == 15:
            i, j = _idx(a), _idx(b)
            if i is None or j is None: r = ERR
            else: st.mem[i], st.mem[j] = st.mem[j], st.mem[i]; r = st.mem[i]
        elif op == 16:
            j = _idx(b)
            if j is None: r = ERR
            else: r = (SCALE * next((i for i in range(j, MEMN) if st.mem[i] != ERR and st.mem[i][0] == a[0]), MEMN), -1)
        elif op in (17, 18):
            i, j = _idx(a, MEMN), _idx(b, MEMN)
            if i is None or j is None or i > j or any(w == ERR for w in st.mem[i:j]): r = ERR
            elif op == 17: r = _num(sum(w[0] for w in st.mem[i:j]))
            else: st.mem[i:j] = sorted(st.mem[i:j], key=lambda w: w[0]); r = ZERO
        elif op == 19:
            t = _idx(b, K - 1)
            if t is None: r = ERR
            else:
                r = a
                if a[0] != 0: nxt = t
        elif op == 20: r = a; out = a
        else: r = ERR
        S[pc] = r
        if r == ERR: out = ERR; break
        pc = nxt
    res = ZERO if out is None else out          # a call without OUT (memory only) returns 0
    if st.ncall < NCALL: st.R[st.ncall] = res
    st.ncall += 1
    return res


def fmt(w):
    """result word -> text (what the Python baseline prints for the same value)"""
    if w == ERR: return 'ERR'
    v = w[0]; s = '-' if v < 0 else ''; v = abs(v)
    ip, fp = divmod(v, SCALE)
    return s + str(ip) + (('.' + str(fp).rjust(6, '0').rstrip('0')) if fp else '')
