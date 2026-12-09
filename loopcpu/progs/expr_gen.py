"""expr_gen (bbh_generic/teamC/teamc_tools.py: build_expr_stack1 / build_expr_stack2, oe='dotnl'; the mixed task's passive
integer-expression tool) as a CPU v2 program: the same function of the token window as the compiled tool, limits included
(window K = 72, bracket depth <= 4, every register |x| <= 10^12 else silent, <= 13 result digits).

At '=' / ' =' / ')=' (CE): the run of expression tokens right before it (digits and every token  ')'* [+ - * ×] ['-'] '('* ['-']
with spaces, ' x', space-only tokens) is scanned left to right as the circuit's pushdown machine: A = finished terms of the
level, R = the current term times the level's coefficient B, Rs = the coefficient of the number being read; brackets push
/ pop frames (SA, SB); a '-' where an operand is expected negates. It answers if the run starts after a separator / with a
leading-space token / at the start of the text, the token before it is no guard (letters, '.', ',', '/', '^', words ...),
the run is well formed, holds a binary operator, and no register overflows.
Output words: digit d -> d + 1, '-' (MN) 11, OS (' ') 12 at CE, OE ('.\\n') 13 after the last digit.
Input words: progs/expr_gen_codes.py (4096 * ANY + v, see progs/gen_teamc.py); token parses in ETAB (generated).
Big registers: sign + 5 base-1000 limbs (REG[6 r .. 6 r + 5]).
"""
from minirt import arr

K = 72
DMAX = 4
RN = 128
ANYW = 4096
NL = 5
RA = 0
RB = 1
RR = 2
RS = 3
SAB = 4
SBB = 8
T0 = 12
T1 = 13
RV = 14

ETAB = arr(65, [1200, 400, 400, 400, 440, 480, 520, 560, 640, 401, 441, 402, 403, 416, 415, 455, 495, 405, 445, 425, 410, 450, 430, 630, 415, 415, 40, 80, 120, 160, 280, 240, 1, 41, 81, 121, 161, 2, 42, 3, 4, 17, 57, 7, 12, 16, 56, 6, 46, 11, 51, 31, 15, 55, 95, 255, 35, 5, 45, 25, 1610, 50, 30, 230, 15])

RING = arr(256)
REG = arr(96)
DIG = arr(16)
pp = 0
valid = 0
neg = 0
nd = 0
st = 0
em = 0


def sym(o):
    return RING[pp + RN - o]


def vof(x):
    if x >= ANYW:
        return x - ANYW
    return x


def isex(x):
    v = vof(x)
    return 1 <= v <= 10 or 16 <= v < 100


def ef(x):
    return ETAB[vof(x) - 16]


def rz(r):
    for i in range(0, 6):
        REG[6 * r + i] = 0


def rone(r):
    rz(r)
    REG[6 * r + 1] = 1


def rcp(d, s):
    for i in range(0, 6):
        REG[6 * d + i] = REG[6 * s + i]


def isz(r):
    for i in range(1, 6):
        if REG[6 * r + i] > 0:
            return 0
    return 1


def rneg(r):
    if isz(r) == 0:
        REG[6 * r] = 1 - REG[6 * r]


def cmpmag(x, y):
    """1 if |x| >= |y|"""
    i = NL
    while i >= 1:
        a = REG[6 * x + i]
        b = REG[6 * y + i]
        if a > b:
            return 1
        if a < b:
            return 0
        i -= 1
    return 1


def radd(d, x, y):
    """d = x + y (d may be x or y); via T1"""
    sx = REG[6 * x]
    sy = REG[6 * y]
    if sx == sy:
        cy = 0
        for i in range(1, 6):
            s = REG[6 * x + i] + REG[6 * y + i] + cy
            cy = 0
            if s >= 1000:
                s -= 1000
                cy = 1
            REG[6 * T1 + i] = s
        REG[6 * T1] = sx
    else:
        if cmpmag(x, y):
            hi = x
            lo = y
        else:
            hi = y
            lo = x
        bw = 0
        for i in range(1, 6):
            a = REG[6 * hi + i]
            b = REG[6 * lo + i] + bw
            bw = 0
            if a < b:
                a += 1000
                bw = 1
            REG[6 * T1 + i] = a - b
        REG[6 * T1] = REG[6 * hi]
    if isz(T1):
        REG[6 * T1] = 0
    rcp(d, T1)


def rmul(d, x, m):
    """d = x * m, 0 <= m <= 10"""
    cy = 0
    for i in range(1, 6):
        s = REG[6 * x + i] * m + cy
        cy = s // 1000
        REG[6 * d + i] = s - 1000 * cy
    REG[6 * d] = REG[6 * x]
    if isz(d):
        REG[6 * d] = 0


def big(r):
    """|r| > 10^12"""
    b = 6 * r
    if REG[b + 5] > 1:
        return 1
    if REG[b + 5] == 1:
        for i in range(1, 5):
            if REG[b + i] > 0:
                return 1
    return 0


def evalx():
    """stack 1 at CE: sets valid, neg, nd, DIG (most significant first)"""
    global valid, neg, nd
    valid = 0
    neg = 0
    nd = 0
    if isex(sym(1)) == 0:
        return
    t = 2
    while t < K and isex(sym(t)):
        t += 1
    if t >= K:
        return
    x = sym(t)
    v = vof(x)
    if v == 100:
        return
    v1 = vof(sym(t - 1))
    if v == 101 and 1 <= v1 <= 10:
        return
    ok = 0
    if x < ANYW:
        ok = 1
    if v == 200 or v == 1200:
        ok = 1
    if v1 >= 16 and (ETAB[v1 - 16] // 400) % 2 == 1:
        ok = 1
    if ok == 0:
        return
    rz(RA)
    rone(RB)
    rone(RR)
    rz(RS)
    for j in range(4, 12):
        rz(j)
    exp = 1
    dep = 0
    inn = 0
    hop = 0
    o = t - 1
    while True:
        dg = 0
        nc = 0
        op = 0
        pre = 0
        nop = 0
        post = 0
        if o == 0:
            if vof(sym(0)) == 3000:
                nc = 1
        else:
            v = vof(sym(o))
            if v <= 10:
                dg = v
            else:
                f = ETAB[v - 16]
                nc = f % 5
                op = (f // 5) % 4
                pre = (f // 20) % 2
                nop = (f // 40) % 5
                post = (f // 200) % 2
        # (1) closes
        if nc > 0:
            if exp == 1 or dep < nc:
                return
            for k in range(0, nc - 1):
                radd(RR, RR, SAB + k)
            radd(RR, RR, RA)
            if big(RR):
                return
            rcp(RA, SAB + nc - 1)
            rcp(RB, SBB + nc - 1)
            for j in range(0, DMAX):
                if j + nc < DMAX:
                    rcp(SAB + j, SAB + j + nc)
                    rcp(SBB + j, SBB + j + nc)
                else:
                    rz(SAB + j)
                    rz(SBB + j)
            dep -= nc
        # (2) operator
        if op > 0:
            if exp == 0:
                if op <= 2:
                    radd(RA, RA, RR)
                    if big(RA):
                        return
                    rcp(RR, RB)
                    if op == 2:
                        rneg(RR)
                exp = 1
                hop = 1
            else:
                if op == 3:
                    return
                if op == 2:
                    rneg(RR)
        # (3) unary minus before the brackets
        if pre:
            if exp == 0:
                return
            rneg(RR)
        # (4) push nop levels
        if nop > 0:
            if exp == 0 or dep + nop > DMAX:
                return
            j = DMAX - 1
            while j >= 0:
                if j > nop - 1:
                    rcp(SAB + j, SAB + j - nop)
                    rcp(SBB + j, SBB + j - nop)
                elif j == nop - 1:
                    rcp(SAB + j, RA)
                    rcp(SBB + j, RB)
                else:
                    rz(SAB + j)
                    rcp(SBB + j, RR)
                if j == 0:
                    break
                j -= 1
            rz(RA)
            rcp(RB, RR)
            dep += nop
        # (5) unary minus after the brackets
        if post:
            if exp == 0:
                return
            rneg(RR)
        # (6) a digit
        if dg > 0:
            if exp == 0 and inn == 0:
                return
            if inn == 0:
                rcp(RS, RR)
                rmul(RR, RS, dg - 1)
            else:
                rmul(RR, RR, 10)
                rmul(T0, RS, dg - 1)
                radd(RR, RR, T0)
            if big(RR):
                return
            exp = 0
            inn = 1
        else:
            inn = 0
        if o == 0:
            break
        o -= 1
    if hop == 0 or exp == 1 or dep != 0:
        return
    radd(RV, RA, RR)
    if big(RV):
        return
    valid = 1
    neg = REG[6 * RV]
    digits()


def digits():
    """DIG = digits of |V| (most significant first), nd = their count"""
    global nd
    for i in range(0, 5):
        l = REG[6 * RV + 1 + i]
        h = l // 100
        l -= 100 * h
        te = l // 10
        DIG[3 * i] = l - 10 * te
        DIG[3 * i + 1] = te
        DIG[3 * i + 2] = h
    n = 15
    while n > 1 and DIG[n - 1] == 0:
        n -= 1
    nd = n
    i = 0
    j = n - 1
    while i < j:
        a = DIG[i]
        DIG[i] = DIG[j]
        DIG[j] = a
        i += 1
        j -= 1


def on_token(c):
    global pp, st, em
    pp = (pp + 1) % RN
    RING[pp] = c
    RING[pp + RN] = c
    v = vof(c)
    if v >= 1000:
        evalx()
        st = 1 if valid else 0
        return 12 if valid else 0
    if st == 0:
        return 0
    if st == 1:
        if 16 <= v < 100 and ETAB[v - 16] // 800 == 1:
            em = 0
            if neg:
                st = 2
                return 11
            st = 3
            return DIG[0] + 1
        st = 0
        return 0
    if st == 2:
        if 16 <= v < 100 and ETAB[v - 16] // 800 == 2:
            st = 3
            return DIG[0] + 1
        st = 0
        return 0
    if 1 <= v <= 10:
        em += 1
        if em < nd:
            return DIG[em] + 1
        if em == nd:
            return 13
        return 0
    st = 0
    return 0
