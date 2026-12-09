"""interval_gen (bbh_generic/teamB/circuits_B.py, interval_stack1 + emitter) as a CPU v2 program: the same function of the
token window as the paper's compiled tool, including its limits (window K = 128, hours 0..100, <= 4 gaps, J = 40 reply
slots; a longer reply is cut after 40 tokens).

Call:  <tool_call>interval A-B busy C-D, E-F, ...</tool_call>  ->  <tool_response>X-Y, Z-W</tool_response> | none | (error: empty)
Input words (progs/interval_gen_codes.py): digit d -> d + 1, 'am' 11, 'pm' 12, '-' 13, ',' 14, ' ' 15, <tool_call> 16,
</tool_call> 17, <tool_response> 18, </tool_response> 19, 'interval' 20, ' busy' 21, anything else 0.
Output: digit d -> d + 1, am 11, pm 12, '-' 13, ',' 14, ' ' 15, OS 16, OE 17, 'none' 18, 0 silent.

Circuit rules reproduced: an interval is a '-' inside the call with 'h[am|pm]' on both sides in the same notation (1 or 2
digits; am/pm hours 1..12), the window is the first valid interval in the text, every later valid one is busy; the call is
accepted iff #'-' = #valid intervals = #',' + 2, exactly one ' busy', every token inside the call is accounted for by the
counts (NAME, ' busy', ',', each interval with the space before it), no token outside the tool's alphabet, <= 4 gaps.
Positions of ' busy' / ',' / ' ' are NOT checked (counts only), as in the circuit. The reply is written by position:
slot j at the j-th token after '</tool_call>', whatever the host writes in between.
"""
from minirt import arr

AM = 11
PM = 12
DASH = 13
COMMA = 14
SP = 15
CS = 16
CE = 17
NAME = 20
BUSY = 21
KW = 128
RN = 128
J = 40
NH = 101
O_AM = 11
O_PM = 12
O_DASH = 13
O_COMMA = 14
O_SP = 15
O_OS = 16
O_OE = 17
O_NONE = 18

RING = arr(128)
BS = arr(102)
BE = arr(102)
OUTT = arr(40)
GS = arr(4)
GE = arr(4)
pp = 0
nout = 0
ek = 99
a1 = 0
a2 = 0
a3 = 0
a4 = 0
b1 = 0
b2 = 0
b3 = 0
la1 = 0
la2 = 0
lp1 = 0
lp2 = 0
ra1 = 0
ra2 = 0
rp1 = 0
rp2 = 0
al = 0
ar = 0


def sym(o):
    if o >= KW:
        return 0
    return RING[(pp + RN - o) % RN]


def sm(o, k):
    if o < k:
        return 0
    return sym(o - k)


def isd(c):
    return 1 <= c <= 10


def isu(c):
    return c == AM or c == PM


def push(t):
    global nout
    if nout < J:
        OUTT[nout] = t
    nout += 1


def pushnum(h):
    if h >= 100:
        push(2)
        push(1)
        push(1)
    elif h >= 10:
        push(h // 10 + 1)
        push(h % 10 + 1)
    else:
        push(h + 1)


def pushtime(h, ampm):
    if ampm == 0:
        pushnum(h)
        return
    if h == 0 or h == 24:
        push(2)
        push(3)
        push(O_AM)
        return
    if h == 12:
        push(2)
        push(3)
        push(O_PM)
        return
    if h > 12:
        pushnum(h - 12)
        push(O_PM)
    else:
        pushnum(h)
        push(O_AM)


def parse():
    global nout, a1, a2, a3, a4, b1, b2, b3, la1, la2, lp1, lp2, ra1, ra2, rp1, rp2, al, ar
    nout = 0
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
    for h in range(0, 102):
        BS[h] = 0
        BE[h] = 0
    ndash = 0
    nval = 0
    ncomma = 0
    nbusy = 0
    nfor = 0
    ntok = 0
    havef = 0
    s0 = 0
    e0 = 0
    ampm = 0
    o = c - 1
    while o >= 1:
        x = sym(o)
        if x == 0:
            nfor += 1
        elif x == COMMA:
            ncomma += 1
        elif x == BUSY:
            nbusy += 1
        elif x == DASH:
            ndash += 1
            a1 = sym(o + 1)
            a2 = sym(o + 2)
            a3 = sym(o + 3)
            a4 = sym(o + 4)
            b1 = sm(o, 1)
            b2 = sm(o, 2)
            b3 = sm(o, 3)
            la1 = isu(a1) and isd(a2) and not isd(a3)
            la2 = isu(a1) and isd(a2) and isd(a3) and not isd(a4)
            lp1 = isd(a1) and not isd(a2)
            lp2 = isd(a1) and isd(a2) and not isd(a3)
            ra1 = isd(b1) and isu(b2)
            ra2 = isd(b1) and isd(b2) and isu(b3)
            rp1 = isd(b1) and not isd(b2) and not isu(b2)
            rp2 = isd(b1) and isd(b2) and not isd(b3) and not isu(b3)
            al = la1 or la2
            ar = ra1 or ra2
            if (al and ar) or ((lp1 or lp2) and (rp1 or rp2)):
                nl = 0
                if la1:
                    nl = a2 - 1
                elif la2:
                    nl = (a2 - 1) + 10 * (a3 - 1)
                elif lp1:
                    nl = a1 - 1
                else:
                    nl = (a1 - 1) + 10 * (a2 - 1)
                if ra1 or rp1:
                    nr = b1 - 1
                else:
                    nr = 10 * (b1 - 1) + (b2 - 1)
                bad = 0
                if al and (nl < 1 or nl >= 13):
                    bad = 1
                if ar and (nr < 1 or nr >= 13):
                    bad = 1
                if bad == 0:
                    pml = al and a1 == PM
                    pmr = (ra1 and b2 == PM) or (ra2 and b3 == PM)
                    sv = nl
                    ev = nr
                    if al and nl == 12:
                        sv = 0
                    if pml:
                        sv += 12
                    if ar and nr == 12:
                        ev = 0
                        if not pmr:
                            ev = 24
                    if pmr:
                        ev += 12
                    nval += 1
                    if la1:
                        ntok += 4
                    elif la2:
                        ntok += 5
                    elif lp1:
                        ntok += 3
                    else:
                        ntok += 4
                    if ra1:
                        ntok += 2
                    elif ra2:
                        ntok += 3
                    elif rp1:
                        ntok += 1
                    else:
                        ntok += 2
                    if havef == 0:
                        havef = 1
                        s0 = sv
                        e0 = ev
                        ampm = 1 if al else 0
                    elif sv < ev:
                        BS[sv] += 1
                        BE[ev] += 1
        o -= 1
    if havef == 0 or ndash != nval or nval != ncomma + 2 or nbusy != 1 or nfor > 0:
        push(O_OS)
        push(O_OE)
        return
    if c - 1 != 1 + nbusy + ncomma + ntok:
        push(O_OS)
        push(O_OE)
        return
    # free hours = window minus busy; maximal runs
    run = 0
    prev = 0
    ng = 0
    for h in range(0, NH + 1):
        f = 0
        if h < NH:
            run += BS[h]
            run -= BE[h]
            if s0 <= h and h < e0 and run == 0:
                f = 1
        if f and not prev:
            ng += 1
            if ng <= 4:
                GS[ng - 1] = h
        if prev and not f:
            if ng <= 4:
                GE[ng - 1] = h
        prev = f
    if ng > 4:
        push(O_OS)
        push(O_OE)
        return
    push(O_OS)
    for k in range(0, ng):
        pushtime(GS[k], ampm)
        push(O_DASH)
        pushtime(GE[k], ampm)
        if k + 1 < ng:
            push(O_COMMA)
            push(O_SP)
    if ng == 0:
        push(O_NONE)
    push(O_OE)


def on_token(c):
    global pp, ek
    pp = (pp + 1) % RN
    RING[pp] = c
    if c == CE:
        parse()
        ek = 0
    else:
        if ek < J:
            ek += 1
    if ek < J and ek < nout:
        return OUTT[ek]
    return 0
