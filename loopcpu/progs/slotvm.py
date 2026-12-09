"""The latent-port slot interpreter (loopcpu/port5/SPEC.md) as a CPU v2 program: one fixed program for every task.
Its semantics are those of the plain-Python reference loopcpu/port5/vm_ref.py (checked by port5/check_slotvm.py).

One call = one on_token(c) (c ignored): the host (port5/slotvm_io.py) has written the call's K = 8 slots and M = 8 data
words into RAM; the program runs the slots and leaves the result word in OW (and in R[call] for calls 0..7). MEM, R and
the call counter persist across the calls of one answer (a fresh answer = a fresh RAM image).

Word = 10 RAM cells: [tag, l0 .. l7, pos + 1]; tag 0 = value >= 0, 1 = value < 0, 2 = ERR; l0..l7 the magnitude of
v = value * 10^6 in base-1000 limbs (least significant first; |v| < 10^24 = 1000^8 is exactly 8 limbs, so a carry out
of l7 is the overflow); zero always has tag 0; pos + 1 = 0 means pos = -1. The word ZERO is ten 0 cells.
"""
from minirt import arr

WS = 10                # cells per word
CW = 0                 # constant words C0 .. C19 (0..15, 24, 60, 100, 1000), initialized
DW = 200               # data words D0 .. D7 (written by the host before each call)
SW = 280               # slot results S0 .. S7 (zeroed at the start of each call)
RW = 360               # call results R0 .. R7 (persist within an answer)
MW = 440               # MEM[16]
OW = 600               # the call's result word
SL = 610               # slots: (op, a, b) x 8 (written by the host)
TW = 634               # scratch result word
XW = 644               # swap temporary
PR = 654               # product limbs (16)
UN = 670               # dividend / remainder limbs (12)
VV = 682               # divisor limbs (8)
QQ = 690               # quotient limbs (11)
AP = 701               # SUMR: sum of the non-negative words (9 limbs)
AN = 710               # SUMR: sum of the magnitudes of the negative words (9 limbs)
PM = 719               # SORT: word addresses (16)
SB = 735               # SORT: buffer (16 words)
NTOT = 895
ERRT = 2
BAD = 99               # idx(): not an index

RAM = arr(NTOT, [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,       # C0
    0, 0, 0, 1, 0, 0, 0, 0, 0, 0,       # C1
    0, 0, 0, 2, 0, 0, 0, 0, 0, 0,       # C2
    0, 0, 0, 3, 0, 0, 0, 0, 0, 0,       # C3
    0, 0, 0, 4, 0, 0, 0, 0, 0, 0,       # C4
    0, 0, 0, 5, 0, 0, 0, 0, 0, 0,       # C5
    0, 0, 0, 6, 0, 0, 0, 0, 0, 0,       # C6
    0, 0, 0, 7, 0, 0, 0, 0, 0, 0,       # C7
    0, 0, 0, 8, 0, 0, 0, 0, 0, 0,       # C8
    0, 0, 0, 9, 0, 0, 0, 0, 0, 0,       # C9
    0, 0, 0, 10, 0, 0, 0, 0, 0, 0,      # C10
    0, 0, 0, 11, 0, 0, 0, 0, 0, 0,      # C11
    0, 0, 0, 12, 0, 0, 0, 0, 0, 0,      # C12
    0, 0, 0, 13, 0, 0, 0, 0, 0, 0,      # C13
    0, 0, 0, 14, 0, 0, 0, 0, 0, 0,      # C14
    0, 0, 0, 15, 0, 0, 0, 0, 0, 0,      # C15
    0, 0, 0, 24, 0, 0, 0, 0, 0, 0,      # C24
    0, 0, 0, 60, 0, 0, 0, 0, 0, 0,      # C60
    0, 0, 0, 100, 0, 0, 0, 0, 0, 0,     # C100
    0, 0, 0, 0, 1, 0, 0, 0, 0, 0,       # C1000
])
ncall = 0              # calls made in this answer (saturates at 8)


# ------------------------------------------------------------------ words
def copyw(src, dst):
    RAM[dst] = RAM[src]
    RAM[dst + 1] = RAM[src + 1]
    RAM[dst + 2] = RAM[src + 2]
    RAM[dst + 3] = RAM[src + 3]
    RAM[dst + 4] = RAM[src + 4]
    RAM[dst + 5] = RAM[src + 5]
    RAM[dst + 6] = RAM[src + 6]
    RAM[dst + 7] = RAM[src + 7]
    RAM[dst + 8] = RAM[src + 8]
    RAM[dst + 9] = RAM[src + 9]


def zerow(dst):
    RAM[dst] = 0
    RAM[dst + 1] = 0
    RAM[dst + 2] = 0
    RAM[dst + 3] = 0
    RAM[dst + 4] = 0
    RAM[dst + 5] = 0
    RAM[dst + 6] = 0
    RAM[dst + 7] = 0
    RAM[dst + 8] = 0
    RAM[dst + 9] = 0


def setint(dst, k):
    """dst = the integer k (0 <= k < 1000), pos -1"""
    zerow(dst)
    RAM[dst + 3] = k


def nonzero(w):
    if RAM[w + 1] != 0 or RAM[w + 2] != 0 or RAM[w + 3] != 0 or RAM[w + 4] != 0:
        return 1
    if RAM[w + 5] != 0 or RAM[w + 6] != 0 or RAM[w + 7] != 0 or RAM[w + 8] != 0:
        return 1
    return 0


def topl(w):
    """number of significant limbs of w's magnitude (0 for zero)"""
    i = 8
    while i > 0 and RAM[w + i] == 0:
        i -= 1
    return i


def cmpmag(x, y):
    """|x| vs |y|: 0 less, 1 equal, 2 greater"""
    i = 8
    while i > 0:
        if RAM[x + i] != RAM[y + i]:
            if RAM[x + i] > RAM[y + i]:
                return 2
            return 0
        i -= 1
    return 1


def cmpval(x, y):
    """x.v vs y.v (signed, neither ERR): 0 less, 1 equal, 2 greater"""
    sx = RAM[x]
    sy = RAM[y]
    if sx != sy:
        if sx == 1:
            return 0
        return 2
    c = cmpmag(x, y)
    if sx == 1:
        return 2 - c
    return c


def idx(w, hi):
    """w as an index 0..hi (an integer word >= 0), else BAD"""
    if RAM[w] != 0 or RAM[w + 1] != 0 or RAM[w + 2] != 0 or RAM[w + 4] != 0:
        return BAD
    if RAM[w + 5] != 0 or RAM[w + 6] != 0 or RAM[w + 7] != 0 or RAM[w + 8] != 0:
        return BAD
    k = RAM[w + 3]
    if k > hi:
        return BAD
    return k


# ------------------------------------------------------------------ arithmetic (results: tag ERR on overflow)
def addsub(x, y, neg, dst):
    """dst = x + y (neg = 0) or x - y (neg = 1), pos -1"""
    sx = RAM[x]
    sy = RAM[y]
    if neg:
        sy = 1 - sy
    if sx == sy:
        carry = 0
        for i in range(1, 9):
            t = RAM[x + i] + RAM[y + i] + carry
            if t >= 1000:
                RAM[dst + i] = t - 1000
                carry = 1
            else:
                RAM[dst + i] = t
                carry = 0
        RAM[dst] = sx
        if carry:
            RAM[dst] = ERRT
    else:
        if cmpmag(x, y) == 0:
            p = y
            q = x
            sx = sy
        else:
            p = x
            q = y
        borrow = 0
        for i in range(1, 9):
            t = RAM[p + i] + 1000 - RAM[q + i] - borrow
            if t >= 1000:
                RAM[dst + i] = t - 1000
                borrow = 0
            else:
                RAM[dst + i] = t
                borrow = 1
        RAM[dst] = sx
    RAM[dst + 9] = 0
    if RAM[dst] != ERRT and nonzero(dst) == 0:
        RAM[dst] = 0


def mulw(x, y, dst):
    """dst = x * y / 10^6 truncated toward 0"""
    for i in range(16):
        RAM[PR + i] = 0
    nx = topl(x)
    ny = topl(y)
    for i in range(nx):
        xi = RAM[x + i + 1]
        if xi == 0:
            continue
        carry = 0
        for j in range(ny):
            t = RAM[i + j + PR] + RAM[y + j + 1] * xi + carry
            carry = t // 1000
            RAM[i + j + PR] = t % 1000
        RAM[i + ny + PR] = carry
    zerow(dst)
    for i in range(10, 16):
        if RAM[PR + i] != 0:
            RAM[dst] = ERRT
            return
    for i in range(8):
        RAM[dst + i + 1] = RAM[PR + i + 2]
    if RAM[x] != RAM[y] and nonzero(dst):
        RAM[dst] = 1


def divide(nu, n):
    """QQ = floor(U / V), U = UN[0 .. nu-1], V = VV[0 .. n-1] (VV[n-1] != 0, nu >= n); the remainder is left in
    UN[0 .. n-1] (UN[n ..] = 0). Knuth's algorithm D in base 1000."""
    if n == 1:
        v0 = RAM[VV]
        rem = 0
        i = nu
        while i > 0:
            i -= 1
            t = rem * 1000 + RAM[UN + i]
            RAM[QQ + i] = t // v0
            rem = t % v0
            RAM[UN + i] = 0
        RAM[UN] = rem
        return
    d = 1000 // (RAM[n - 1 + VV] + 1)
    carry = 0
    for i in range(nu):
        t = RAM[UN + i] * d + carry
        RAM[UN + i] = t % 1000
        carry = t // 1000
    RAM[nu + UN] = carry
    carry = 0
    for i in range(n):
        t = RAM[VV + i] * d + carry
        RAM[VV + i] = t % 1000
        carry = t // 1000
    vt = RAM[n - 1 + VV]
    vs = RAM[n - 2 + VV]
    j = nu - n + 1
    while j > 0:
        j -= 1
        num = RAM[j + n + UN] * 1000 + RAM[j + n - 1 + UN]
        qh = num // vt
        rh = num % vt
        while qh >= 1000 or vs * qh > rh * 1000 + RAM[j + n - 2 + UN]:
            qh -= 1
            rh += vt
            if rh >= 1000:
                break
        borrow = 0
        carry = 0
        for i in range(n):
            p = RAM[VV + i] * qh + carry
            carry = p // 1000
            s = p % 1000 + borrow
            t = RAM[i + j + UN]
            if t >= s:
                RAM[i + j + UN] = t - s
                borrow = 0
            else:
                RAM[i + j + UN] = t + 1000 - s
                borrow = 1
        s = carry + borrow
        t = RAM[j + n + UN]
        if t >= s:
            RAM[j + n + UN] = t - s
        else:
            RAM[j + n + UN] = t + 1000 - s
            qh -= 1
            carry = 0
            for i in range(n):
                t = RAM[i + j + UN] + RAM[VV + i] + carry
                if t >= 1000:
                    RAM[i + j + UN] = t - 1000
                    carry = 1
                else:
                    RAM[i + j + UN] = t
                    carry = 0
            RAM[j + n + UN] = (RAM[j + n + UN] + carry) % 1000
        RAM[QQ + j] = qh
    rem = 0                                    # un-normalize the remainder
    i = n
    while i > 0:
        i -= 1
        t = rem * 1000 + RAM[UN + i]
        RAM[UN + i] = t // d
        rem = t % d


def divw(x, y, dst, ismod):
    """y != 0. ismod = 0: dst = x * 10^6 / y truncated toward 0; ismod = 1: dst = x - y * trunc(x / y)"""
    n = topl(y)
    for i in range(12):
        RAM[UN + i] = 0
    for i in range(11):
        RAM[QQ + i] = 0
    sh = 2 - 2 * ismod
    for i in range(8):
        RAM[i + sh + UN] = RAM[x + i + 1]
    nu = 8 + sh
    while nu > 0 and RAM[nu - 1 + UN] == 0:
        nu -= 1
    for i in range(n):
        RAM[VV + i] = RAM[y + i + 1]
    if nu >= n:
        divide(nu, n)
    zerow(dst)
    if ismod:
        for i in range(n):
            RAM[dst + i + 1] = RAM[UN + i]
        if nonzero(dst):
            RAM[dst] = RAM[x]
        return
    if RAM[QQ + 8] != 0 or RAM[QQ + 9] != 0 or RAM[QQ + 10] != 0:
        RAM[dst] = ERRT
        return
    for i in range(8):
        RAM[dst + i + 1] = RAM[QQ + i]
    if RAM[x] != RAM[y] and nonzero(dst):
        RAM[dst] = 1


# ------------------------------------------------------------------ memory ops
def accum(acc, w):
    """acc (9 limbs) += |w|"""
    carry = 0
    for k in range(8):
        t = RAM[acc + k] + RAM[w + k + 1] + carry
        if t >= 1000:
            RAM[acc + k] = t - 1000
            carry = 1
        else:
            RAM[acc + k] = t
            carry = 0
    RAM[acc + 8] = RAM[acc + 8] + carry


def sumr(i, j, dst):
    """dst = MEM[i] + .. + MEM[j-1] (exact, then the overflow check)"""
    for k in range(9):
        RAM[AP + k] = 0
        RAM[AN + k] = 0
    w = MW + i * 10
    we = MW + j * 10
    while w < we:
        if RAM[w] == 0:
            accum(AP, w)
        else:
            accum(AN, w)
        w += 10
    zerow(dst)
    p = AP
    q = AN
    k = 9
    while k > 0:
        k -= 1
        if RAM[AP + k] != RAM[AN + k]:
            if RAM[AN + k] > RAM[AP + k]:
                p = AN
                q = AP
                RAM[dst] = 1
            break
    borrow = 0
    for k in range(9):
        t = RAM[p + k] + 1000 - RAM[q + k] - borrow
        if t >= 1000:
            t = t - 1000
            borrow = 0
        else:
            borrow = 1
        if k == 8:
            if t != 0:
                RAM[dst] = ERRT
        else:
            RAM[dst + k + 1] = t


def sortm(i, j):
    """stable sort of MEM[i .. j-1] ascending by value"""
    cnt = j - i
    for k in range(cnt):
        RAM[PM + k] = MW + (i + k) * 10
    for k in range(1, cnt):
        key = RAM[PM + k]
        m = k
        while m > 0 and cmpval(RAM[m - 1 + PM], key) == 2:
            RAM[PM + m] = RAM[m - 1 + PM]
            m -= 1
        RAM[PM + m] = key
    for k in range(cnt):
        copyw(RAM[PM + k], SB + k * 10)
    for k in range(cnt):
        copyw(SB + k * 10, MW + (i + k) * 10)


# ------------------------------------------------------------------ one call
def on_token(c):
    global ncall
    w = SW
    while w < SW + 80:
        zerow(w)
        w += 10
    zerow(OW)
    pc = 0
    nex = 0
    err = 0
    while pc < 8:
        nex += 1
        if nex > 256:
            err = 1
            break
        sl = SL + pc * 3
        op = RAM[sl]
        if op == 0:
            pc += 1
            continue
        sa = RAM[sl + 1]
        sb = RAM[sl + 2]
        a = DW + sa * 10 if sa < 24 else (sa - 24) * 10
        b = DW + sb * 10 if sb < 24 else (sb - 24) * 10
        if RAM[a] == ERRT:
            err = 1
            break
        if RAM[b] == ERRT and op != 12 and op != 13 and op != 20:
            err = 1
            break
        dst = SW + pc * 10
        nxt = pc + 1
        if op <= 5:                                    # ADD SUB MUL DIV MOD
            if op == 1:
                addsub(a, b, 0, TW)
            elif op == 2:
                addsub(a, b, 1, TW)
            elif op == 3:
                mulw(a, b, TW)
            else:
                if nonzero(b) == 0:
                    err = 1
                    break
                divw(a, b, TW, op - 4)
            if RAM[TW] == ERRT:
                err = 1
                break
            copyw(TW, dst)
        elif op <= 7:                                  # MIN MAX
            cv = cmpval(a, b)
            if (op == 6 and cv != 2) or (op == 7 and cv != 0):
                copyw(a, dst)
            else:
                copyw(b, dst)
        elif op <= 12:                                 # EQ LT AND OR NOT
            if op == 8:
                k = 1 if cmpval(a, b) == 1 else 0
            elif op == 9:
                k = 1 if cmpval(a, b) == 0 else 0
            elif op == 10:
                k = 1 if nonzero(a) and nonzero(b) else 0
            elif op == 11:
                k = 1 if nonzero(a) or nonzero(b) else 0
            else:
                k = 1 - nonzero(a)
            setint(dst, k)
        elif op <= 15:                                 # LD ST SWAP
            i = idx(a, 15)
            if i == BAD:
                err = 1
                break
            mi = MW + i * 10
            if op == 13:
                copyw(mi, dst)
            elif op == 14:
                copyw(b, mi)
                copyw(b, dst)
            else:
                j = idx(b, 15)
                if j == BAD:
                    err = 1
                    break
                mj = MW + j * 10
                copyw(mi, XW)
                copyw(mj, mi)
                copyw(XW, mj)
                copyw(mi, dst)
        elif op == 16:                                 # FIND
            j = idx(b, 15)
            if j == BAD:
                err = 1
                break
            k = j
            w = MW + j * 10
            while k < 16 and cmpval(w, a) != 1:
                k += 1
                w += 10
            setint(dst, k)
        elif op <= 18:                                 # SUMR SORT
            i = idx(a, 16)
            j = idx(b, 16)
            if i == BAD or j == BAD or i > j:
                err = 1
                break
            if op == 17:
                sumr(i, j, TW)
                if RAM[TW] == ERRT:
                    err = 1
                    break
                copyw(TW, dst)
            else:
                sortm(i, j)
                zerow(dst)
        elif op == 19:                                 # JNZ
            t = idx(b, 7)
            if t == BAD:
                err = 1
                break
            if nonzero(a):
                nxt = t
            copyw(a, dst)
        elif op == 20:                                 # OUT
            copyw(a, OW)
            copyw(a, dst)
        else:
            err = 1
            break
        pc = nxt
    if err:
        zerow(OW)
        RAM[OW] = ERRT
    if ncall < 8:
        copyw(OW, RW + ncall * 10)
        ncall += 1
    return 1
