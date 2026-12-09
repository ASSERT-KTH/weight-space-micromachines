"""order_gen (bbh_generic/teamA/order_gen.py) as a CPU v2 program: the same function of the token window as the paper's
compiled tool, including its limits (window K = 88, N = 2..7 objects, <= 20 constraints, reply <= 7 digits '1'..'7').

Call:  <tool_call>order N:C,C,...[Q]</tool_call>  ->  the tool writes <tool_response>RESULT</tool_response>
Input words (progs/order_gen_codes.py): digit d -> d + 1, ':' 11, ',' 12, '<' 13, '>' 14, '+' 15, '~' 16, '=' 17, '=-' 18,
'!=' 19, '!=-' 20, '?' 21, '?-' 22, '@' 23, ':?' 24, ':@' 25, 'order' 26, ' ' 27, <tool_call> 28, </tool_call> 29,
<tool_response> 30, </tool_response> 31, anything else 0.
Output: digit d (1..7) -> d, OS (<tool_response>) 8, OE (</tool_response>) 9, 0 silent.

Circuit semantics reproduced: the constraints are a SET of presence flags (duplicates harmless); a constraint naming an
object / position above N (or '<' '>' '+' '~' with a == b, or a digit 0, 8, 9) is handled as in the circuit (above N: no
ordering survives; a == b, 0, 8, 9: the call is invalid); the answer is what every surviving ordering agrees on. The
circuit evaluates all orderings at once; here a backtracking search with forward checks: for the full order it looks for
two solutions, for a query it asks, per candidate value, whether an ordering with that value exists (stop at two values).
"""
from minirt import arr

COLON = 11
COMMA = 12
QM = 21
QMM = 22
AT = 23
CQ = 24
CA = 25
NAME = 26
SP = 27
CS = 28
CE = 29
OS = 30
KW = 88
MAXC = 20
RN = 96

RING = arr(192)
pp = 0
SLOT = arr(8)
CO = arr(20)
CA_ = arr(20)
CB = arr(20)
ALW = arr(64)
PERM = arr(9)
POS = arr(9)
NXT = arr(9)
SOL = arr(9)
MAXP = arr(8)
SAV = arr(16)
TC = arr(64)
DEG = arr(8)
ROOT = arr(8)
NB1 = arr(8)
NB2 = arr(8)
SUCC = arr(8)
PRED = arr(8)
mine = 0
st = 0
ek = 0
nn = 0
nc = 0
fixk = 0
fixd = 0
gv = 0
gq = 0
gs2 = 0
gqd = 0
gnc = 0


def sym(o):
    return RING[pp + RN - o]


def isdig(c):
    return 1 <= c <= 10


def dval(c):
    return c - 1 if 1 <= c <= 10 else 0


def ok(x, k):
    if ALW[x * 8 + k] == 0:
        return 0
    for y in range(1, nn + 1):
        if POS[y] == 0:
            if y != x:
                if TC[y * 8 + x] or MAXP[y] <= k:
                    return 0
        elif TC[x * 8 + y]:
            return 0
    l = 0
    if k >= 2:
        l = PERM[k - 1]
    for i in range(0, nc):
        o = CO[i]
        a = CA_[i]
        b = CB[i]
        if o == 2:
            if x == b and l != a:
                return 0
            if x == a and POS[b] > 0:
                return 0
            if l == a and x != b:
                return 0
        elif o == 3:
            if x == a and POS[b] > 0 and POS[b] + 1 != k:
                return 0
            if x == b and POS[a] > 0 and POS[a] + 1 != k:
                return 0
            if l == a and POS[b] == 0 and x != b:
                return 0
            if l == b and POS[a] == 0 and x != a:
                return 0
    return 1


def search(limit):
    """number of orderings (stops at limit) satisfying every constraint and the fix (fixk, fixd); SOL = the first"""
    n = nn
    for x in range(1, n + 1):
        POS[x] = 0
        MAXP[x] = 0
        for p in range(1, n + 1):
            if ALW[x * 8 + p]:
                MAXP[x] = p
        if MAXP[x] == 0:
            return 0
    k = 1
    NXT[1] = 1
    ns = 0
    while k >= 1:
        x = NXT[k]
        got = 0
        while x <= n:
            if POS[x] == 0:
                if ok(x, k):
                    got = x
                    break
            x += 1
        if got == 0:
            k -= 1
            if k >= 1:
                y = PERM[k]
                POS[y] = 0
                NXT[k] = y + 1
            continue
        PERM[k] = got
        POS[got] = k
        if k == n:
            ns += 1
            if ns == 1:
                for j in range(1, n + 1):
                    SOL[j] = PERM[j]
            if ns >= limit:
                return ns
            POS[got] = 0
            NXT[k] = got + 1
            continue
        k += 1
        NXT[k] = 1
    return ns


def parse():
    global mine, nn, gv, gq, gs2, gqd, gnc
    mine = 0
    gv = 0
    for k in range(0, 8):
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
    # N at c - 3, a ':'-class token at c - 4
    if c < 5:
        return
    n = dval(sym(c - 3))
    if not isdig(sym(c - 3)) or n < 2 or n > 7:
        return
    cc = sym(c - 4)
    if cc != COLON and cc != CQ and cc != CA:
        return
    nn = n
    # constraints 'a op b': b at o, op at o + 1, a at o + 2, separator at o + 3 (inside the call), follower at o - 1
    ncons = 0
    big = 0
    o = c - 4
    while o >= 1:
        f = sym(o - 1)
        s3 = sym(o + 3)
        if (f == COMMA or f == QM or f == QMM or f == AT or f == CE) and (s3 == COLON or s3 == COMMA):
            op = sym(o + 1)
            if isdig(sym(o)) and 13 <= op <= 20 and isdig(sym(o + 2)):
                a = dval(sym(o + 2))
                b = dval(sym(o))
                if a < 1 or a > 7 or b < 1 or b > 7:
                    return
                if op <= 16 and a == b:
                    return
                if ncons == MAXC:
                    return
                CO[ncons] = op - 13
                CA_[ncons] = a
                CB[ncons] = b
                ncons += 1
                if a > n or b > n:
                    big = 1
        o -= 1
    # query: digit at offset 1, query token at offset 2
    s1 = sym(1)
    s2 = sym(2)
    hasq = 0
    merged = 0
    if isdig(s1):
        if s2 == QM or s2 == CQ or s2 == QMM or s2 == AT or s2 == CA:
            hasq = 1
        if s2 == CQ or s2 == CA:
            merged = 1
    expect = 4 + 4 * ncons + 2 * hasq
    if ncons >= 1:
        expect -= 1
    if c - 1 + merged != expect:
        return
    if big:
        return                                   # a constraint above N: no ordering survives
    gv = 1
    gq = hasq
    gs2 = s2
    gqd = dval(s1)
    gnc = ncons


def prep():
    """the call is valid: constraints CO / CA_ / CB (gnc), N = nn. Unary constraints -> ALW, pair rules -> CO / CA_ / CB
    (nc); gv = 0 if no ordering can satisfy them (then the reply is empty)"""
    global nc, gv
    n = nn
    ncons = gnc
    gv = 0
    # unary constraints -> allowed positions
    for x in range(1, n + 1):
        for p in range(1, n + 1):
            ALW[x * 8 + p] = 1
    nb = 0
    for i in range(0, ncons):
        op = CO[i]
        a = CA_[i]
        b = CB[i]
        if op >= 4:
            if op == 5 or op == 7:
                b = n + 1 - b
            if op <= 5:
                for p in range(1, n + 1):
                    if p != b:
                        ALW[a * 8 + p] = 0
            else:
                ALW[a * 8 + b] = 0
        else:
            CO[nb] = op
            CA_[nb] = a
            CB[nb] = b
            nb += 1
    nc = nb
    # '+' / '~' pairs must be neighbours in a path: no object with 3 neighbours, no cycle
    for x in range(1, 8):
        DEG[x] = 0
        ROOT[x] = x
        for y in range(1, 8):
            TC[x * 8 + y] = 0
    for i in range(0, nb):
        if CO[i] >= 2:
            a = CA_[i]
            b = CB[i]
            if TC[a * 8 + b] == 0:
                TC[a * 8 + b] = 1
                TC[b * 8 + a] = 1
                DEG[a] += 1
                DEG[b] += 1
                if DEG[a] > 2 or DEG[b] > 2:
                    return
                if DEG[a] == 1:
                    NB1[a] = b
                else:
                    NB2[a] = b
                if DEG[b] == 1:
                    NB1[b] = a
                else:
                    NB2[b] = a
                ra = a
                while ROOT[ra] != ra:
                    ra = ROOT[ra]
                rb = b
                while ROOT[rb] != rb:
                    rb = ROOT[rb]
                if ra == rb:
                    return
                ROOT[ra] = rb
    # precedence: a before b ('a<b', 'b>a', 'a+b'), transitive closure; a cycle -> no ordering. A '~' pair whose order is
    # known is a '+' pair; an object with two neighbours u, w (from '+' / '~') and u before w: u right before it, w right after
    for x in range(1, 8):
        for y in range(1, 8):
            TC[x * 8 + y] = 0
        SUCC[x] = 0
        PRED[x] = 0
    for i in range(0, nb):
        a = CA_[i]
        b = CB[i]
        if CO[i] == 1:
            TC[b * 8 + a] = 1
        elif CO[i] != 3:
            TC[a * 8 + b] = 1
    for rnd in range(0, 3):
        for m in range(1, n + 1):
            for x in range(1, n + 1):
                if TC[x * 8 + m]:
                    for y in range(1, n + 1):
                        if TC[m * 8 + y]:
                            TC[x * 8 + y] = 1
        for x in range(1, n + 1):
            if TC[x * 8 + x]:
                return
        for v in range(1, n + 1):
            if DEG[v] == 2:
                u = NB1[v]
                w = NB2[v]
                if TC[w * 8 + u]:
                    u = NB2[v]
                    w = NB1[v]
                if TC[u * 8 + w]:
                    TC[u * 8 + v] = 1
                    TC[v * 8 + w] = 1
        for i in range(0, nb):
            if CO[i] == 3:
                a = CA_[i]
                b = CB[i]
                if TC[a * 8 + b]:
                    CO[i] = 2
                elif TC[b * 8 + a]:
                    CO[i] = 2
                    CA_[i] = b
                    CB[i] = a
    for i in range(0, nb):
        if CO[i] == 2:                       # '+': one immediate successor / predecessor each
            a = CA_[i]
            b = CB[i]
            if SUCC[a] > 0 and SUCC[a] != b:
                return
            if PRED[b] > 0 and PRED[b] != a:
                return
            SUCC[a] = b
            PRED[b] = a
    # a position open to one object only is closed to the others
    for y in range(1, n + 1):
        cnt = 0
        q = 0
        for p in range(1, n + 1):
            if ALW[y * 8 + p]:
                cnt += 1
                q = p
        if cnt == 0:
            return
        if cnt == 1:
            for x in range(1, n + 1):
                if x != y:
                    ALW[x * 8 + q] = 0
    gv = 1


def solve():
    global fixk, fixd
    n = nn
    s2 = gs2
    if gq == 0:
        if search(2) == 1:
            for k in range(1, n + 1):
                SLOT[k - 1] = SOL[k]
        return
    q = gqd
    if q < 1 or q > n:
        return
    cnt = 0
    ans = 0
    for v in range(1, n + 1):
        if s2 == AT or s2 == CA:
            fixk = v
            fixd = q
        else:
            fixk = q if s2 != QMM else n + 1 - q
            fixd = v
        # the fix: object fixd at position fixk only, nothing else there (ALW saved and restored)
        for p in range(1, n + 1):
            SAV[p] = ALW[fixd * 8 + p]
            SAV[p + 8] = ALW[p * 8 + fixk]
            if p != fixk:
                ALW[fixd * 8 + p] = 0
            if p != fixd:
                ALW[p * 8 + fixk] = 0
        f = search(1)
        for p in range(1, n + 1):
            ALW[p * 8 + fixk] = SAV[p + 8]
            ALW[fixd * 8 + p] = SAV[p]
        if f:
            cnt += 1
            ans = v
            if cnt == 2:
                break
    if cnt == 1:
        SLOT[0] = ans


def emit(k):
    if mine == 0:
        return 0
    if k <= 7 and SLOT[k - 1] > 0:
        return SLOT[k - 1]
    return 9


def on_token(c):
    global pp, st, ek
    pp = (pp + 1) % RN
    RING[pp] = c
    RING[pp + RN] = c
    if c == CE:
        parse()
        if gv:
            prep()
        if gv:
            solve()
        st = 1
        return 8 if mine else 0
    if st == 1:
        if c == OS:
            st = 2
            ek = 1
            return emit(1)
        st = 0
        return 0
    if st == 2:
        if 2 <= c <= 8:
            ek += 1
            if ek <= 8:
                return emit(ek)
            return 0
        st = 0
    return 0
