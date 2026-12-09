"""turtle_gen ('walk'; bbh_generic/teamB/circuits_B.py, turtle_stack1 + emitter) as a CPU v2 program: the same function of
the token window as the paper's compiled tool, including its limits (window K = 128, <= 24 commands, J = 18 reply slots).

Call:  <tool_call>walk turn left, forward 7, left 3, ...</tool_call>  ->  <tool_response>(X, Y) facing <dir></tool_response>
Input words (progs/turtle_gen_codes.py): digit d -> d + 1, ' turn' 11, ' left' 12, ' right' 13, ' around' 14, ' forward' 15,
' backward' 16, ' ' 17, ',' 18, <tool_call> 19, </tool_call> 20, <tool_response> 21, </tool_response> 22, 'walk' 23, else 0.
Output: digit d -> d + 1, '(' 11, '(-' 12, ',' 13, ' ' 14, ' -' 15, ')' 16, ' facing' 17, ' north' 18, ' west' 19,
' south' 20, ' east' 21, OS 22, OE 23, 0 silent.

Circuit rules reproduced: a command is 'turn W' (W = left / around / right, then ',' or '</tool_call>') or 'M N' (M = forward /
left / backward / right not preceded by ' turn', then ' ', 1 or 2 digits, then ',' or '</tool_call>'); the heading of a move
is the sum of the turns earlier in the text (mod 4); accepted iff #commands = #',' + 1 <= 24, every token inside the call is
accounted for (NAME, ',', 2 per turn, 3 / 4 per move), no token outside the alphabet. Any call whose first token is 'walk'
is ours (no check of the token after it). The reply is written by position (slot j at the j-th token after '</tool_call>').
"""
from minirt import arr

TURN = 11
LEFT = 12
RIGHT = 13
AROUND = 14
FWD = 15
BWD = 16
SP = 17
COMMA = 18
CS = 19
CE = 20
NAME = 23
KW = 128
RN = 128
J = 18
NC = 24
O_LP = 11
O_LPM = 12
O_COMMA = 13
O_SP = 14
O_MIN = 15
O_RP = 16
O_FACING = 17
O_N = 18
O_OS = 22
O_OE = 23

RING = arr(128)
OUTT = arr(20)
AMT = arr(4)
pp = 0
nout = 0
ek = 99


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


def endc(c):
    return c == COMMA or c == CE


def push(t):
    global nout
    if nout < J:
        OUTT[nout] = t
    nout += 1


def pushnum(x):
    if x >= 1000:
        push(x // 1000 + 1)
    if x >= 100:
        push((x // 100) % 10 + 1)
    if x >= 10:
        push((x // 10) % 10 + 1)
    push(x % 10 + 1)


def parse():
    global nout
    nout = 0
    c = 0
    o = 1
    while o < KW:
        if sym(o) == CS:
            c = o
            break
        o += 1
    if c < 2:
        return
    if sym(c - 1) != NAME:
        return
    for k in range(0, 4):
        AMT[k] = 0
    ncomma = 0
    nfor = 0
    ncmd = 0
    ntok = 0
    hrun = 0
    o = c - 1
    while o >= 1:
        x = sym(o)
        if x == 0:
            nfor += 1
        elif x == COMMA:
            ncomma += 1
        else:
            up = sym(o + 1)
            if up == TURN:
                if (x == LEFT or x == AROUND or x == RIGHT) and endc(sm(o, 1)):
                    ncmd += 1
                    ntok += 2
                    if x == LEFT:
                        hrun += 1
                    elif x == AROUND:
                        hrun += 2
                    else:
                        hrun += 3
            elif x == FWD or x == LEFT or x == BWD or x == RIGHT:
                if sm(o, 1) == SP and isd(sm(o, 2)):
                    d2 = sm(o, 3)
                    n = 0
                    v = 0
                    if endc(d2):
                        n = 3
                        v = sm(o, 2) - 1
                    elif isd(d2) and endc(sm(o, 4)):
                        n = 4
                        v = 10 * (sm(o, 2) - 1) + d2 - 1
                    if n > 0:
                        ncmd += 1
                        ntok += n
                        r = 0
                        if x == LEFT:
                            r = 1
                        elif x == BWD:
                            r = 2
                        elif x == RIGHT:
                            r = 3
                        if hrun <= 75:
                            k = (hrun % 4 + r) % 4
                            AMT[k] += v
        o -= 1
    if ncmd != ncomma + 1 or ncmd > NC or nfor > 0 or c - 1 != 1 + ncomma + ntok:
        push(O_OS)
        push(O_OE)
        return
    push(O_OS)
    # AMT: 0 north, 1 west, 2 south, 3 east
    if AMT[3] >= AMT[1]:
        push(O_LP)
        pushnum(AMT[3] - AMT[1])
    else:
        push(O_LPM)
        pushnum(AMT[1] - AMT[3])
    push(O_COMMA)
    if AMT[0] >= AMT[2]:
        push(O_SP)
        pushnum(AMT[0] - AMT[2])
    else:
        push(O_MIN)
        pushnum(AMT[2] - AMT[0])
    push(O_RP)
    push(O_FACING)
    if hrun <= 75:
        push(O_N + hrun % 4)
    else:
        push(0)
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
