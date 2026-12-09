"""Demo / compiler test: multi-limb (base 1000) multiplication and decimal printing.
Tokens: digit codes 1..10 (= digit + 1) build numbers; code 11 = '*', code 12 = '='; after '=' the program outputs
the product's decimal digits one per token (output = digit + 1), then 13 = end."""
from minirt import arr

NL = 12                        # limbs per number (base 1000): 36 digits
A = arr(NL)
B = arr(NL)
P = arr(2 * NL)
OUTD = arr(80)
which = 0                      # 0: reading A, 1: reading B
nout = 0
pos = 0


def shift_in(d, isb):
    """number = number * 10 + d, on A or B."""
    carry = d
    for i in range(NL):
        if isb:
            v = B[i] * 10 + carry
            B[i] = v % 1000
        else:
            v = A[i] * 10 + carry
            A[i] = v % 1000
        carry = v // 1000


def multiply():
    for i in range(2 * NL):
        P[i] = 0
    for i in range(NL):
        if A[i] == 0:
            continue
        carry = 0
        for j in range(NL):
            v = P[i + j] + B[j] * A[i] + carry
            P[i + j] = v % 1000
            carry = v // 1000
        k = i + NL
        while carry > 0:
            v = P[k] + carry
            P[k] = v % 1000
            carry = v // 1000
            k += 1


def render():
    """P -> decimal digits in OUTD (most significant first); returns the count."""
    n = 0
    top = 2 * NL - 1
    while top > 0 and P[top] == 0:
        top -= 1
    v = P[top]
    if v >= 100:
        OUTD[n] = v // 100; n += 1
    if v >= 10:
        OUTD[n] = v // 10 % 10; n += 1
    OUTD[n] = v % 10; n += 1
    i = top
    while i > 0:
        i -= 1
        OUTD[n] = P[i] // 100; OUTD[n + 1] = P[i] // 10 % 10; OUTD[n + 2] = P[i] % 10
        n += 3
    return n


def on_token(c):
    global which, nout, pos
    if 1 <= c <= 10:
        shift_in(c - 1, which)
        return 0
    if c == 11:
        which = 1
        return 0
    if c == 12:
        multiply()
        nout = render()
        pos = 0
    if pos < nout:
        pos += 1
        return OUTD[pos - 1] + 1
    if pos == nout and nout > 0:
        nout = 0
        return 13
    return 0
