"""track_gen (bbh_generic/teamA/track_gen.py) as a CPU v2 program: the same function of the token window as the paper's
compiled tool, including its limits (window K = 96, <= 9 slots, <= 20 operations, reply <= 9 digits).

Call:  <tool_call>track S:OPS[Q]</tool_call>  ->  the tool writes <tool_response>RESULT</tool_response>
Input words (progs/track_gen_codes.py): digit d -> d + 1, ':' 11, ',' 12, '=' 13, '<' 14, '?' 15, '@' 16, ':?' 17, ':@' 18,
'track' 19, ' ' 20, <tool_call> 21, </tool_call> 22, <tool_response> 23, </tool_response> 24, anything else 0.
Output: digit d -> d + 1, OS (<tool_response>) 11, OE (</tool_response>) 12, 0 silent.
"""
from minirt import arr

COLON = 11
COMMA = 12
EQ = 13
LT = 14
QM = 15
AT = 16
CQ = 17
CA = 18
NAME = 19
SP = 20
CS = 21
CE = 22
OS = 23
KW = 96
NMAX = 9
MAXOPS = 20
RN = 128

RING = arr(256)
pp = 0
V = arr(10)
SLOT = arr(10)
OPT = arr(20)
OPX = arr(20)
OPY = arr(20)
mine = 0
st = 0
ek = 0


def sym(o):
    return RING[pp + RN - o]


def isdig(c):
    return 1 <= c <= 10


def dval(c):
    return c - 1 if 1 <= c <= 10 else 0


def parse():
    global mine
    mine = 0
    for k in range(0, 10):
        SLOT[k] = 0
    c = 0
    o = 1
    while o < KW:
        if sym(o) == CS:
            c = o
            break
        o += 1
    if c < 3:
        return
    if sym(c - 1) != NAME or sym(c - 2) != SP:
        return
    mine = 1
    # initial values: digit k (1..) at offset c - 2 - k
    n = 0
    while n < 10 and c >= 4 + n and isdig(sym(c - 3 - n)):
        n += 1
    if n == 10 or n == 0:
        return
    if c < 4 + n:
        return
    cc = sym(c - 3 - n)
    if cc != COLON and cc != CQ and cc != CA:
        return
    for k in range(1, n + 1):
        V[k] = dval(sym(c - 2 - k))
    # operations, earliest text first (largest offset)
    nops = 0
    oplen = 0
    o = c - 3
    while o >= 1:
        a0 = sym(o - 1)
        if (a0 == COMMA or a0 == QM or a0 == AT or a0 == CE) and isdig(sym(o)):
            s1 = sym(o + 1)
            t = 0
            if isdig(s1):
                s2 = sym(o + 2)
                if s2 == COLON or s2 == COMMA:
                    t = 1
                    x = dval(s1)
            elif s1 == EQ or s1 == LT:
                if o + 3 < c and isdig(sym(o + 2)):
                    s3 = sym(o + 3)
                    if s3 == COLON or s3 == COMMA:
                        t = 2 if s1 == EQ else 3
                        x = dval(sym(o + 2))
            if t > 0:
                if nops == MAXOPS:
                    return
                OPT[nops] = t
                OPX[nops] = x
                OPY[nops] = dval(sym(o))
                nops += 1
                oplen += 2 if t == 1 else 3
        o -= 1
    # apply (an out-of-range operation makes the call invalid)
    for r in range(0, nops):
        t = OPT[r]
        x = OPX[r]
        y = OPY[r]
        if x < 1 or x > n:
            return
        if t == 2:
            V[x] = y
        else:
            if y < 1 or y > n or x == y:
                return
            if t == 1:
                v = V[x]
                V[x] = V[y]
                V[y] = v
            else:
                V[x] = V[y]
    # query at offsets 1 (digit) and 2 (mark)
    s1 = sym(1)
    s2 = sym(2)
    hq = 0
    ha = 0
    if isdig(s1):
        if s2 == QM or s2 == CQ:
            hq = 1
        if s2 == AT or s2 == CA:
            ha = 1
    merged = 1 if (s2 == CQ or s2 == CA) else 0
    expect = 3 + n + oplen + nops + 2 * (hq + ha)
    if nops >= 1:
        expect -= 1
    if c - 1 + merged != expect:
        return
    qd = dval(s1)
    if hq:
        if 1 <= qd <= n:
            SLOT[0] = V[qd] + 1
        return
    if ha:
        nm = 0
        pos = 0
        for p in range(1, n + 1):
            if V[p] == qd:
                nm += 1
                pos = p
        if nm == 1:
            SLOT[0] = pos + 1
        return
    for k in range(1, n + 1):
        SLOT[k - 1] = V[k] + 1


def emit(k):
    if mine == 0:
        return 0
    if k <= NMAX and SLOT[k - 1] > 0:
        return SLOT[k - 1]
    return 12


def on_token(c):
    global pp, st, ek
    pp = (pp + 1) % RN
    RING[pp] = c
    RING[pp + RN] = c
    if c == CE:
        parse()
        st = 1
        return 11 if mine else 0
    if st == 1:
        if c == OS:
            st = 2
            ek = 1
            return emit(1)
        st = 0
        return 0
    if st == 2:
        if isdig(c):
            ek += 1
            if ek <= 10:
                return emit(ek)
            return 0
        st = 0
    return 0
