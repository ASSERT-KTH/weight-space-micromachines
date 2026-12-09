"""truth_gen (bbh_generic/teamB/circuits_B.py, truth_stack1 + emitter) as a CPU v2 program: the same function of the token
window as the paper's compiled tool, including its limits (window K = 128, 62 output slots, people 1..12, 12 propagation
rounds).

Call:  <tool_call>truth CLAUSE; CLAUSE; ...</tool_call>  ->  <tool_response>k true|false|unknown, ...</tool_response>
Input words (progs/truth_gen_codes.py): digit d -> d + 1, ' true' 11, ' false' 12, ' says' 13, ';' 14, ' ' 15,
<tool_call> 16, </tool_call> 17, <tool_response> 18, </tool_response> 19, 'truth' 20, anything else 0.
Output (R_OUT order): digit d -> d + 1, ' true' 11, ' false' 12, ' unknown' 13, ',' 14, ' ' 15, <tool_response> 16,
</tool_response> 17, 0 silent.

Semantics (from the circuit): at '</tool_call>' the call after the most recent <tool_call> (which must be followed by
'truth' and ' ') is parsed backwards: a clause ends at ' true' / ' false' followed by ';' or the current token, and is
'K W' or 'K says J W' (K, J one or two digits, preceded by ' ' and then ';' or 'truth'). The call is valid iff
#clauses = #';' + 1, every number is 1..12, every token inside belongs to a clause (or is 'truth' or ';'), no token
outside the alphabet, and no contradiction after 12 synchronous rounds (known / value of every person from the facts and
the same / opposite edges, used in both directions). The emitter then writes slot j when the '</tool_call>' is j tokens
back, whatever the host wrote in between (invalid own call: '<tool_response></tool_response>'; another tool's call: silent).
"""
from minirt import arr

TRUE = 11
FALSE = 12
SAYS = 13
SEMI = 14
SP = 15
CS = 16
CE = 17
NAME = 20
KW = 128
NJ = 62
NV = 12
NC = 40

RING = arr(128)
pp = 0
SLOT = arr(62)
FT = arr(13)
FF = arr(13)
KN = arr(13)
VL = arr(13)
NK = arr(13)
NVV = arr(13)
MENT = arr(13)
EA = arr(40)
EB = arr(40)
ETY = arr(40)
nedge = 0
ns_ = 0
ek = 0
act = 0


def sym(o):
    if o >= KW:
        return 0
    return RING[(pp + KW - o) % KW]


def isdig(c):
    return 1 <= c <= 10


def dval(c):
    return c - 1 if 1 <= c <= 10 else 0


def cstart(o):
    if sym(o) != SP:
        return 0
    s = sym(o + 1)
    return 1 if (s == SEMI or s == NAME) else 0


def put(j, v):
    if j < NJ:
        SLOT[j] = v


def parse():
    global nedge
    for j in range(0, NJ):
        SLOT[j] = 0
    c = 0
    o = 1
    while o < KW:
        if sym(o) == CS:
            c = o
            break
        o += 1
    if c < 2:
        return
    if sym(c - 1) != NAME or sym(c - 2) != SP:
        return
    # own call: from here on at least the empty response
    SLOT[0] = 16
    SLOT[1] = 17
    for k in range(0, 13):
        FT[k] = 0
        FF[k] = 0
        MENT[k] = 0
    nedge = 0
    nsemi = 0
    ncl = 0
    ntok = 0
    for o in range(1, c):
        s = sym(o)
        if s == 0:
            return
        if s == SEMI:
            nsemi += 1
    for o in range(1, c):
        if o > KW - 2:
            break
        w = sym(o)
        if w != TRUE and w != FALSE:
            continue
        p = sym(o - 1)
        if p != SEMI and p != CE:
            continue
        t = 0
        subj = 0
        ref = 0
        if isdig(sym(o + 1)):
            s2 = sym(o + 2)
            if isdig(s2):
                nr = 2
                ref = 10 * dval(s2) + dval(sym(o + 1))
            else:
                nr = 1
                ref = dval(sym(o + 1))
            # fact 'K W' (K = the digits just read)
            if cstart(o + 1 + nr):
                t = 1
                subj = ref
                ref = 0
                ln = nr + 2
            elif sym(o + nr + 1) == SP and sym(o + nr + 2) == SAYS:
                b = o + nr + 3
                if isdig(sym(b)):
                    if isdig(sym(b + 1)):
                        ns = 2
                        subj = 10 * dval(sym(b + 1)) + dval(sym(b))
                    else:
                        ns = 1
                        subj = dval(sym(b))
                    if cstart(b + ns):
                        t = 2
                        ln = ns + nr + 4
        if t == 0:
            continue
        ncl += 1
        ntok += ln
        if subj < 1 or subj > NV:
            return
        if t == 1:
            MENT[subj] = 1
            if w == TRUE:
                FT[subj] = 1
            else:
                FF[subj] = 1
        else:
            if ref < 1 or ref > NV:
                return
            MENT[subj] = 1
            MENT[ref] = 1
            if nedge < NC:
                EA[nedge] = subj
                EB[nedge] = ref
                ETY[nedge] = 1 if w == TRUE else 0
                nedge += 1
    if ncl != nsemi + 1:
        return
    if c - 1 != 1 + nsemi + ntok:
        return
    # propagation: 12 synchronous rounds
    for k in range(1, 13):
        KN[k] = 1 if (FT[k] or FF[k]) else 0
        VL[k] = FT[k]
    for r in range(0, NV):
        for k in range(1, 13):
            NK[k] = 1 if (FT[k] or FF[k]) else 0
            NVV[k] = FT[k]
        for e in range(0, nedge):
            a = EA[e]
            b = EB[e]
            ty = ETY[e]
            if KN[b]:
                NK[a] = 1
                if ty:
                    if VL[b]:
                        NVV[a] = 1
                elif VL[b] == 0:
                    NVV[a] = 1
            if KN[a]:
                NK[b] = 1
                if ty:
                    if VL[a]:
                        NVV[b] = 1
                elif VL[a] == 0:
                    NVV[b] = 1
        for k in range(1, 13):
            KN[k] = NK[k]
            VL[k] = NVV[k]
    # contradictions
    for k in range(1, 13):
        if FF[k] and (FT[k] or VL[k]):
            return
    for e in range(0, nedge):
        a = EA[e]
        b = EB[e]
        if KN[a] and KN[b]:
            same = 1 if VL[a] == VL[b] else 0
            if same != ETY[e]:
                return
    # response
    j = 1
    for k in range(1, 13):
        if MENT[k]:
            if k >= 10:
                put(j, 2)
                put(j + 1, k - 9)
                j += 2
            else:
                put(j, k + 1)
                j += 1
            if VL[k]:
                put(j, 11)
            elif KN[k]:
                put(j, 12)
            else:
                put(j, 13)
            j += 1
            later = 0
            for u in range(k + 1, 13):
                if MENT[u]:
                    later = 1
            if later:
                put(j, 14)
                put(j + 1, 15)
                j += 2
    put(j, 17)


def on_token(c):
    global pp, ek, act
    pp = (pp + 1) % KW
    RING[pp] = c
    if c == CE:
        parse()
        ek = 0
        act = 1
        return SLOT[0]
    if act:
        ek += 1
        if ek < NJ:
            return SLOT[ek]
        act = 0
    return 0
