"""bool_gen (bbh_generic/teamC/teamc_tools.py: build_bool_stack1 / build_bool_stack2, dot=True; the mixed task's passive
boolean tool) as a CPU v2 program: the same function of the token window as the compiled tool, limits included
(window K = 48, nesting <= 4 levels, W = 2).

At '=' / ' =' / ')=' (CE): the run of boolean tokens right before it (every vocabulary token  [' '] ')'* '('* [WORD], WORD in
True/False/true/false/not/and/or, and space-only tokens) is evaluated left to right with Python precedence, if it starts at
a separator / a leading-space token / the start of the text and the token before it is no guard token (other operators,
capitalised And/Or/Not, ...). Outputs: ' True' (1) / ' False' (2) at CE when the run is a well-formed expression with at least
one and/or/not, then '.' (3) right after if the host writes ' True' / ' False' there.
Input words: progs/bool_gen_codes.py (4096 * ANY + v, see progs/gen_teamc.py); token parses in WTAB (generated).
"""
from minirt import arr

K = 48
DMAX = 4
RN = 64
ANYW = 4096

WTAB = arr(56, [150, 150, 150, 150, 155, 155, 160, 165, 170, 151, 151, 156, 152, 152, 153, 200, 175, 250, 200, 225, 275, 175, 5, 5, 10, 10, 15, 20, 55, 30, 105, 55, 80, 130, 30, 1, 1, 6, 6, 11, 16, 21, 2, 2, 7, 3, 3, 4, 4, 50, 25, 100, 50, 75, 125, 25])

RING = arr(128)
SA = arr(6)
SB = arr(6)
SG = arr(6)
pp = 0
valid = 0
value = 0
prevce = 0


def sym(o):
    return RING[pp + RN - o]


def vof(x):
    if x >= ANYW:
        return x - ANYW
    return x


def wid(x):
    """W token index + 1 (0: not a boolean token)"""
    v = vof(x)
    if v >= 1000:
        return 0
    if v > 600:
        return v - 600
    if v > 300:
        return v - 300
    if 1 <= v < 100:
        return v
    return 0


def evalb():
    global valid, value
    valid = 0
    value = 0
    if wid(sym(1)) == 0:
        return
    t = 2
    while t < K and wid(sym(t)) > 0:
        t += 1
    if t >= K:
        return
    x = sym(t)
    v = vof(x)
    if v == 100:
        return
    ok = 0
    if x < ANYW:
        ok = 1
    if v == 200 or v == 1200:
        ok = 1
    w = wid(sym(t - 1))
    if WTAB[w - 1] >= 150:
        ok = 1
    if ok == 0:
        return
    a = 0
    r = 1
    b = 1
    par = 0
    gp = 0
    exp = 1
    dep = 0
    hop = 0
    for j in range(0, 6):
        SA[j] = 0
        SB[j] = 0
        SG[j] = 0
    o = t - 1
    while True:
        if o == 0:
            nc = 1 if vof(sym(0)) == 3000 else 0
            no = 0
            wd = 0
        else:
            f = WTAB[wid(sym(o)) - 1]
            nc = f % 5
            no = (f // 5) % 5
            wd = (f // 25) % 6
        for k in range(0, nc):
            if exp == 1 or dep < 1:
                return
            g = 1 if (a + r) > 0 else 0
            if gp:
                r = 1 if (b == 1 and g == 0) else 0
            else:
                r = g
            a = SA[1]
            b = SB[1]
            gp = SG[1]
            for j in range(1, DMAX):
                SA[j] = SA[j + 1]
                SB[j] = SB[j + 1]
                SG[j] = SG[j + 1]
            SA[DMAX] = 0
            SB[DMAX] = 0
            SG[DMAX] = 0
            dep -= 1
        for k in range(0, no):
            if exp == 0 or dep >= DMAX:
                return
            j = DMAX
            while j > 1:
                SA[j] = SA[j - 1]
                SB[j] = SB[j - 1]
                SG[j] = SG[j - 1]
                j -= 1
            SA[1] = a
            SB[1] = b
            SG[1] = gp
            a = 0
            b = r
            gp = par
            par = 0
            dep += 1
        if wd == 1 or wd == 2 or wd == 3:
            if exp == 0:
                return
        if wd == 4 or wd == 5:
            if exp == 1:
                return
        if wd == 1 or wd == 2:
            val = 0
            if wd == 1 and par == 0:
                val = 1
            if wd == 2 and par == 1:
                val = 1
            r = 1 if (r == 1 and val == 1) else 0
            par = 0
            exp = 0
        elif wd == 3:
            par = 1 - par
            hop = 1
        elif wd == 4:
            exp = 1
            hop = 1
        elif wd == 5:
            a = 1 if (a + r) > 0 else 0
            r = b
            exp = 1
            hop = 1
        if o == 0:
            break
        o -= 1
    if hop == 0 or exp == 1 or dep != 0:
        return
    valid = 1
    value = 1 if (a + r) > 0 else 0


def on_token(c):
    global pp, prevce
    pp = (pp + 1) % RN
    RING[pp] = c
    RING[pp + RN] = c
    v = vof(c)
    if v >= 1000:
        evalb()
        prevce = 1
        if valid:
            return 1 if value else 2
        return 0
    if prevce == 1:
        prevce = 0
        if 300 < v < 1000 and valid:
            return 3
    return 0
