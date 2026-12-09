"""calc_gen (bbh_generic/teamC/teamc_tools.build_calc_gen, the mixed task's calculator): calc_s4 below with Team C's two
changes, as a CPU v2 program. (1) teamC/calc_neg.py: a negative second operand written with its own sign token after a spaced
operator ('8.8 / -0.4'); an operator directly preceded by another operator is never the main operator. (2) the call fires
only if the run of calculator tokens right before '=' (digits, a point between digits, operators, ' ', ' $') contains a
decimal point or a division (the cases expr_gen does not cover). Everything else is calc_s4's program, unchanged:

The paper's GSM calculator implant calc_s4 (micromachines/circuits/calc.py, build(spaced=True, dotveto=True)) as a
CPU v2 program: same input symbols, same output symbols at the same positions (a drop-in for its e).

Input word per token (the reader's code): 1..10 digit d+1, 11 '+', 12 '-', 13 '*', 14 ' x' / ' ×', 15 '/', 16 '.',
17..20 the merged '+-' '--' '*-' '/-', 21 '=' / ' =', 22 a newline token, 23 '$', 24 ' $', 25 ' ', 0 anything else.
Output word: 0 silent, d+1 digit d, 11 '.', 12 '-', 13 OS (at '=': the host writes the space), 14 OE (end / veto).

Semantics (from the circuit): at '=' parse 'A op B' backwards from the window of the last K tokens (A after a start
token ' ' '$' ' $' or a newline token, optionally signed with '-'; B negative only through a merged token; operands up
to 18 integer and 6 fraction digits; spaced 'a / b' or unspaced 'a/b'); a two-operation chain 'a op1 b op2 c' is
reduced to one operation (+- +-, +- *, * any, / *, / /) when its partial result is exact; any token without a symbol
between the last start token and '=' rejects the call. Exact + - * / on fixed point (/ truncated to 6 decimals).
Then: OS at '=', the sign right after the host's space, the digits (integer part without leading zeros, '.', the
fraction without trailing zeros), OE at the end, and OE again if the host writes '.' after a finished number.
"""
from minirt import arr

K = 54                 # window (tokens, offset 0 = current)
NI = 18                # integer digits of an operand
F = 6                  # fraction digits of an operand
D = 6                  # decimals of a quotient (truncated)
OPLEN = 25             # max chars of an operand
NB = 12                # max chars of a chain's middle operand / first operand's scan limit
KU = 36                # unified result index of the units digit (index k = 1.. MSB first)
KT = 48                # last result index
RB = 64                # ring size (each token is stored at i and i + RB)
NL = 9                 # limbs of an operand (base 1000), value * 10^6
CE = 21
DOT = 16
O_DOT = 11
O_MINUS = 12
O_OS = 13
O_OE = 14

RING = arr(2 * RB)
rp = 0                 # next ring slot
cur = 0                # RB + slot of the current token: RING[cur - o] is the token at offset o (o < K)
# parse results
p_n = 0                # first offset (relative) that is not a digit / point
p_ok = 0               # the run is a valid operand
p_dot = 0              # relative offset of the point (0: none)
OA = arr(NL)
OB = arr(NL)
OC = arr(NL)
T1 = arr(2 * NL)
RES = arr(2 * NL)
U = arr(2 * NL)
V = arr(NL)
QQ = arr(2 * NL)
POW = arr(3, [1, 10, 100])
# call state (what the attention hop copies from the most recent '=')
valid = 0
isdiv = 0
neg = 0
scale = 0              # fraction digits of RES (6, or 12 for a product)
k0 = 0                 # index of the first digit to write
lastnz = 0             # index of the last non-zero fraction digit (KU if none)
# emission tracking since the last '='
pos = 0                # tokens since '=' (k)
act = 0
nd = 0
ns = 0


def tok(o):
    if o >= K:
        return 0
    return RING[cur - o]


def isop(c):
    return 11 <= c <= 15 or 17 <= c <= 20


def opkind(c):
    """0 '+', 1 '-', 2 '*', 3 '/' for a plain or merged operator token."""
    if c >= 17:
        return c - 17
    if c >= 14:
        return c - 12          # 14 ' x' -> 2, 15 '/' -> 3
    return c - 11


def parse(base, maxn, dst):
    """Operand whose last char is at absolute offset base + 1 (relative offset 1), scanning back at most to relative
    offset maxn. Sets p_n (first non-digit/point), p_dot, p_ok; dst = value * 10^6 in base-1000 limbs."""
    global p_n, p_ok, p_dot
    for i in range(NL):
        dst[i] = 0
    n = 1
    ndot = 0
    jd = 0
    while n <= maxn:
        c = tok(base + n)
        if c == DOT:
            ndot += 1
            jd = n
        elif not 1 <= c <= 10:
            break
        n += 1
    p_n = n
    p_dot = jd
    p_ok = 0
    if n > maxn or n < 2 or ndot > 1:
        return
    if ndot == 0:
        if n - 1 > NI:
            return
        fr = 0
    else:
        if jd < 2 or jd > F + 1:
            return
        if n - jd - 1 < 1 or n - jd - 1 > NI:
            return
        fr = jd - 1
    p_ok = 1
    # digits: relative offset o (1 = least significant char); place in the value * 10^6
    pl = F - fr                # place of the char at offset 1
    for o in range(1, n):
        if o == jd:
            continue
        c = tok(base + o)
        dst[pl // 3] += (c - 1) * POW[pl % 3]
        pl += 1


def iszero(x):
    for i in range(NL):
        if x[i] > 0:
            return 0
    return 1


def cmp(x, y):
    """1 if x >= y (NL limbs)."""
    i = NL
    while i > 0:
        i -= 1
        if x[i] != y[i]:
            if x[i] > y[i]:
                return 1
            return 0
    return 1


def add_to(x, y, dst):
    """dst = x + y (NL limbs, dst has NL + 1 limbs used)."""
    carry = 0
    for i in range(NL):
        t = x[i] + y[i] + carry
        if t >= 1000:
            dst[i] = t - 1000
            carry = 1
        else:
            dst[i] = t
            carry = 0
    dst[NL] = carry
    for i in range(NL + 1, 2 * NL):
        dst[i] = 0


def sub_to(x, y, dst):
    """dst = x - y for x >= y."""
    borrow = 0
    for i in range(NL):
        t = x[i] + 1000 - y[i] - borrow
        if t >= 1000:
            dst[i] = t - 1000
            borrow = 0
        else:
            dst[i] = t
            borrow = 1
    for i in range(NL, 2 * NL):
        dst[i] = 0


def mul_to(x, y, dst):
    """dst = x * y (2 NL limbs)."""
    for i in range(2 * NL):
        dst[i] = 0
    for i in range(NL):
        xi = x[i]
        if xi == 0:
            continue
        carry = 0
        for j in range(NL):
            t = dst[i + j] + y[j] * xi + carry
            carry = t // 1000
            dst[i + j] = t % 1000
        k = i + NL
        while carry > 0:
            t = dst[k] + carry
            carry = t // 1000
            dst[k] = t % 1000
            k += 1


def copy_lo(src, sh, dst):
    """dst[0:NL] = src[sh:sh+NL] (a limb shift down)."""
    for i in range(NL):
        dst[i] = src[i + sh]


def prod_exact(x, y):
    """chain product: T1 = x*y (value * 10^12); ok iff it has <= 6 decimals and < 10^24 after rescaling."""
    mul_to(x, y, T1)
    if T1[0] > 0 or T1[1] > 0:
        return 0
    for i in range(10, 2 * NL):
        if T1[i] > 0:
            return 0
    return 1


def divide():
    """QQ = floor(OA * 10^6 / OB) (both value * 10^6): the quotient * 10^6, truncated."""
    # numerator U = OA shifted up 2 limbs; strip common low zero limbs of U and OB
    for i in range(2 * NL):
        U[i] = 0
        QQ[i] = 0
    for i in range(NL):
        U[i + 2] = OA[i]
    nu = NL + 2
    zb = 0
    while OB[zb] == 0:
        zb += 1
    zu = 0
    while zu < zb and U[zu] == 0:
        zu += 1
    for i in range(NL):
        if i + zu < NL:
            V[i] = OB[i + zu]
        else:
            V[i] = 0
    for i in range(nu):
        if i + zu < nu:
            U[i] = U[i + zu]
        else:
            U[i] = 0
    nu -= zu
    n = NL
    while V[n - 1] == 0:
        n -= 1
    if n == 1:
        v0 = V[0]
        rem = 0
        i = nu
        while i > 0:
            i -= 1
            t = rem * 1000 + U[i]
            QQ[i] = t // v0
            rem = t % v0
        return
    # Knuth D, base 1000
    d = 1000 // (V[n - 1] + 1)
    carry = 0
    for i in range(nu):
        t = U[i] * d + carry
        U[i] = t % 1000
        carry = t // 1000
    U[nu] = carry
    carry = 0
    for i in range(n):
        t = V[i] * d + carry
        V[i] = t % 1000
        carry = t // 1000
    vt = V[n - 1]
    vs = V[n - 2]
    j = nu - n + 1
    while j > 0:
        j -= 1
        num = U[j + n] * 1000 + U[j + n - 1]
        qh = num // vt
        rh = num % vt
        while qh >= 1000 or vs * qh > rh * 1000 + U[j + n - 2]:
            qh -= 1
            rh += vt
            if rh >= 1000:
                break
        borrow = 0
        carry = 0
        for i in range(n):
            p = V[i] * qh + carry
            carry = p // 1000
            s = p % 1000 + borrow
            t = U[i + j]
            if t >= s:
                U[i + j] = t - s
                borrow = 0
            else:
                U[i + j] = t + 1000 - s
                borrow = 1
        s = carry + borrow
        t = U[j + n]
        if t >= s:
            U[j + n] = t - s
        else:
            U[j + n] = t + 1000 - s
            qh -= 1
            carry = 0
            for i in range(n):
                t = U[i + j] + V[i] + carry
                if t >= 1000:
                    U[i + j] = t - 1000
                    carry = 1
                else:
                    U[i + j] = t
                    carry = 0
            U[j + n] = (U[j + n] + carry) % 1000
        QQ[j] = qh


def digit_at(k):
    """result digit at unified index k (RES holds the magnitude * 10^scale)."""
    if k < 1 or k > KT:
        return 0
    pl = KU + scale - k
    if pl >= 3 * 2 * NL:
        return 0
    return RES[pl // 3] // POW[pl % 3] % 10


def finish():
    """k0 (first digit index) and lastnz (last non-zero fraction digit index) from RES / scale."""
    global k0, lastnz
    top = 2 * NL - 1
    while top > 0 and RES[top] == 0:
        top -= 1
    v = RES[top]
    pt = 3 * top
    if v >= 100:
        pt += 2
    elif v >= 10:
        pt += 1
    if v > 0 and pt >= scale + 1:
        k0 = KU + scale - pt
    else:
        k0 = KU
    lastnz = KU
    if scale > 0:
        b = 0
        while b < 2 * NL - 1 and RES[b] == 0:
            b += 1
        v = RES[b]
        if v > 0:
            pb = 3 * b
            if v % 10 == 0:
                pb += 1
                if v % 100 == 0:
                    pb += 1
            if pb < scale:
                lastnz = KU + scale - pb


def gate():
    """the run of calculator tokens before '=' holds a decimal point or a division"""
    o = 1
    hit = 0
    while o < K:
        c = tok(o)
        if 1 <= c <= 10 or isop(c) or c == 24 or c == 25:
            if c == 15 or c == 20:
                hit = 1
        elif c == DOT and o + 1 < K and 1 <= tok(o - 1) <= 10 and 1 <= tok(o + 1) <= 10:
            hit = 1
        else:
            break
        o += 1
    return hit


def at_eq():
    """'=' : parse the call, compute it; sets valid, neg, RES, scale, k0, lastnz. -> 1 if valid."""
    global valid, isdiv, neg, scale
    valid = 0
    isdiv = 0
    neg = 0
    if not gate():
        return 0
    # ---- B, the operator
    parse(0, OPLEN + 1, OB)
    okB = p_ok
    n = p_n
    c = tok(n)
    if isop(c):
        c2 = tok(n + 1)
        if isop(c2):               # calc_neg: '-' at n is B's sign, the operator sits at n + 1
            if c != 12:
                return 0
            pk = n + 1
            sB = 1
            if c2 >= 17:
                op = 9             # a merged token there: no operation (as in calc_s4's spaced case)
            else:
                op = opkind(c2)
        else:
            pk = n
            op = opkind(c)
            sB = 1 if c >= 17 else 0
    elif c >= 24 and isop(tok(n + 1)):
        pk = n + 1
        c = tok(pk)
        sB = 0
        if c >= 17:
            op = 9             # a merged token after a lone space: no operation (the circuit computes 0)
        else:
            op = opkind(c)
    else:
        return 0
    if n > OPLEN + 1:
        return 0
    # ---- A
    parse(pk, OPLEN + 1, OA)
    na = p_n
    okA = p_ok
    c = tok(pk + na)
    sA = 0
    if 22 <= c <= 25:
        termA = 1
    elif c == 12 and 22 <= tok(pk + na + 1) <= 25:
        termA = 1
        sA = 1
    else:
        termA = 0
    okA = okA and termA
    chain = 22 <= c <= 25 and isop(tok(pk + na + 1))
    if chain:
        # two-operation chain a op1 b op2 c: here OA = b (middle), OB = c
        if not okA:
            return 0
        if n > NB + 1 or na > NB + 1:
            return 0
        j = pk + na + 2
        if j + NB + 2 >= K:
            return 0
        c1 = tok(j - 1)
        if c1 >= 17:
            return 0
        op1 = opkind(c1)
        for i in range(NL):
            OC[i] = OB[i]          # c
        parse(j - 1, NB + 2, OB)   # a -> OB (temporarily)
        if not p_ok:
            return 0
        if not 22 <= tok(j - 1 + p_n) <= 25:
            return 0
        if p_n <= NB + 1 and isop(tok(j + p_n)):
            return 0               # three operations (the circuit only looks for one after a <= 12-char a)
        if sB:
            return 0
        # now: OB = a, OA = b, OC = c
        if op1 <= 1 and op <= 1:                   # (a op1 b) op c
            if op1 == 0:
                add_to(OB, OA, T1)
                if T1[NL] > 0 or T1[8] > 0:
                    return 0
            else:
                if not cmp(OB, OA):
                    return 0
                sub_to(OB, OA, T1)
            copy_lo(T1, 0, OA)
            for i in range(NL):
                OB[i] = OC[i]
        elif op1 <= 1 and op == 2:                 # a op1 (b * c)
            if not prod_exact(OA, OC):
                return 0
            for i in range(NL):
                OA[i] = OB[i]
            copy_lo(T1, 2, OB)
            op = op1
        elif op1 == 2:                             # (a * b) op c
            if not prod_exact(OB, OA):
                return 0
            copy_lo(T1, 2, OA)
            for i in range(NL):
                OB[i] = OC[i]
        elif op1 == 3 and op == 2:                 # (a * c) / b
            if not prod_exact(OB, OC):
                return 0
            for i in range(NL):
                OC[i] = OA[i]
            copy_lo(T1, 2, OA)
            for i in range(NL):
                OB[i] = OC[i]
            op = 3
        elif op1 == 3 and op == 3:                 # a / (b * c)
            if not prod_exact(OA, OC):
                return 0
            for i in range(NL):
                OA[i] = OB[i]
            copy_lo(T1, 2, OB)
            op = 3
        else:
            return 0
        sA = 0
        okA = 1
    if not okA or not okB:
        return 0
    # ---- unknown tokens between the last start token and '='
    o = 1
    while o < K - 1:
        c = tok(o)
        if 22 <= c <= 25:
            break
        if c == 0:
            # rejected only if a start token exists further back in the window
            u = o + 1
            while u < K:
                if 22 <= tok(u) <= 25:
                    return 0
                u += 1
            break
        o += 1
    # ---- compute
    if op == 3:
        if iszero(OB):
            return 0
        isdiv = 1
        divide()
        for i in range(2 * NL):
            RES[i] = QQ[i]
        scale = F
        if sA != sB and not iszero(RES):
            neg = 1
    elif op == 2:
        mul_to(OA, OB, RES)
        scale = 2 * F
        if sA != sB and not iszero(RES):
            neg = 1
    elif op <= 1:
        eff = (sA + sB + op) % 2           # 1: the magnitudes are subtracted
        scale = F
        if eff == 0:
            add_to(OA, OB, RES)
            neg = sA
        elif cmp(OA, OB):
            sub_to(OA, OB, RES)
            neg = sA
        else:
            sub_to(OB, OA, RES)
            neg = 1 - sA
        if iszero(RES):
            neg = 0
    else:
        for i in range(2 * NL):
            RES[i] = 0
        scale = F
    finish()
    valid = 1
    return 1


def on_token(c):
    global rp, cur, pos, act, nd, ns
    RING[rp] = c
    RING[rp + RB] = c
    cur = rp + RB
    rp += 1
    if rp == RB:
        rp = 0
    if c == CE:
        at_eq()
        pos = 0
        act = 1
        nd = 0
        ns = 0
        if valid:
            return O_OS
        return 0
    if act == 0:
        return 0
    pos += 1
    if pos > 49:
        act = 0
        return 0
    if pos == 1:
        if c < 24:
            act = 0
            return 0
    elif 1 <= c <= 10:
        nd += 1
    elif c == DOT or c == 12:
        ns += 1
        if ns > 2:
            act = 0
            return 0
    else:
        act = 0
        return 0
    if not valid:
        return 0
    # ---- what to write next (stack 2)
    if pos == 1 and neg:
        return O_MINUS
    hp = ns - neg
    if ns < neg:
        hp = 0
    kc = k0 + nd
    dot0 = c == DOT
    frac = KU + 1 <= kc <= KT + 1
    endf = 0
    if frac:
        if isdiv:
            endf = kc > lastnz or kc >= KU + D + 1
        else:
            endf = kc > lastnz or kc == KT + 1
    if frac and endf and not dot0:
        return O_OE
    if dot0 and ((frac and endf) or hp >= 2):
        return O_OE
    if kc == KU + 1 and hp == 0 and not endf:
        return O_DOT
    return digit_at(kc) + 1
