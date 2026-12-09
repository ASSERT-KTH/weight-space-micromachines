"""Continuous CPU: the slot language of SPEC.md / vm_ref.py with a continuous program and continuous inputs.

Program, per slot k: op weights P[k] (a distribution over the 21 ops), operand weights QA[k], QB[k] (over the 44
sources). Inputs: data words (v, pi): v a real number (float64, in units, not x10^6) and pi a vector over context
positions (an entity / position word has mass 1 there, a number 0).

Running a slot: a = QA[k] . X, b = QB[k] . X over the sources X (data words, this call's slot results, earlier
call results, constants), both v and pi; result r = sum_o P[k, o] * f_o(a, b) with continuous op versions:
  ADD SUB MUL DIV(a b / (b^2 + 1e-12)) exact on reals (no 6-decimal truncation); MOD a - b * trunc(a / b) with the
  quotient held constant; MIN / MAX the selected word (piecewise linear); EQ = 1 - min(|a - b|, 1), LT = clip(b - a,
  0, 1), AND / OR / NOT on nz(x) = min(|x|, 1): exact whenever differences are 0 or at least 1 (integers, booleans,
  entity keys), a ramp of width 1 in between.
Memory (16 words, kept across the calls of one answer, like R): soft addressing by linear interpolation, w_i =
max(0, 1 - |i - a|) (exact at integer addresses): LD reads w . MEM, ST blends MEM toward b with w, SWAP applies the
soft transposition I + (wa - wb)(wb - wa)^T, FIND is the first-hit distribution over i >= b of EQ(MEM_i, a), SUMR
weights MEM_i by i in [a, b), SORT applies the sorting permutation of the current values. Memory side effects are
scaled by the slot's ST / SWAP / SORT weight; the call result accumulates OUT with its weight (no OUT -> 0).
Values are clipped to |v| < 10^18 (the exact CPU's ERR limit). Control flow: the slots run in the order the exact CPU ran them (vm_ref trace), so JNZ loops need no soft pc.
At one-hot programs and exact inputs every result equals vm_ref's (up to the 6-decimal truncation of MUL / DIV);
check_softvm.py tests that on the SFT data and on random programs."""
import torch
import vm_ref as V

K, M, MEMN, NCALL, NOPS = V.K, V.M, V.MEMN, V.NCALL, len(V.OPS)
F64 = torch.float64
O = V.OP
LIMV = 1e18                                      # |v| >= 10^18 is ERR in the exact CPU; continuous values are clipped


def hat(x, n):
    """weights over 0..n-1 for a real index x: linear interpolation (one-hot at integers)"""
    return (1 - (torch.arange(n, dtype=F64, device=x.device) - x).abs()).clamp(min=0)


def nz(x):
    return x.abs().clamp(max=1)


class SoftState:
    """MEM and R of one answer, as continuous words: values (n,) and positions (n, T)"""
    def __init__(s, T, device='cpu'):
        s.mv = torch.zeros(MEMN, dtype=F64, device=device); s.mp = torch.zeros(MEMN, T, dtype=F64, device=device)
        s.rv = torch.zeros(NCALL, dtype=F64, device=device); s.rp = torch.zeros(NCALL, T, dtype=F64, device=device)
        s.n, s.T = 0, T

    def grow(s, T):
        if T > s.T:
            pad = lambda x: torch.cat([x, x.new_zeros(x.shape[0], T - s.T)], 1)
            s.mp, s.rp, s.T = pad(s.mp), pad(s.rp), T


def run_call(st, P, QA, QB, dv, dp, trace):
    """P (K, 21), QA / QB (K, 44), dv (M,), dp (M, T) -> result (v scalar, pi (T,)); updates st (MEM, R)."""
    if dp.shape[1] < st.T: dp = torch.cat([dp, dp.new_zeros(dp.shape[0], st.T - dp.shape[1])], 1)
    T = dp.shape[1]
    st.grow(T)
    dev = dv.device
    cv = torch.tensor([float(c) for c in V.CONSTS], dtype=F64, device=dev)
    Sv = torch.zeros(K, dtype=F64, device=dev); Sp = torch.zeros(K, T, dtype=F64, device=dev)
    ov = torch.zeros((), dtype=F64, device=dev); op_ = torch.zeros(T, dtype=F64, device=dev)
    mv, mp = st.mv, st.mp
    ii = torch.arange(MEMN, dtype=F64, device=dev)
    zT = torch.zeros(T, dtype=F64, device=dev)
    for pc in trace:
        Xv = torch.cat([dv, Sv, st.rv, cv]); Xp = torch.cat([dp, Sp, st.rp, dp.new_zeros(len(V.CONSTS), T)])
        av, bv = QA[pc] @ Xv, QB[pc] @ Xv
        ap, bp = QA[pc] @ Xp, QB[pc] @ Xp
        p = P[pc]
        wa, wb = hat(av, MEMN), hat(bv, MEMN)
        # memory ops
        ld_v, ld_p = wa @ mv, wa @ mp
        st_mv = mv + wa * (bv - mv); st_mp = mp + wa[:, None] * (bp[None] - mp)
        A, B, Ap, Bp = wa @ mv, wb @ mv, wa @ mp, wb @ mp
        sw_mv = mv + (wa - wb) * (B - A); sw_mp = mp + (wa - wb)[:, None] * (Bp - Ap)[None]
        sw_v, sw_p = wa @ sw_mv, wa @ sw_mp
        h = (ii - bv + 1).clamp(0, 1) * (1 - nz(mv - av))                       # i >= b and MEM_i == a
        surv = torch.cumprod(torch.cat([h.new_ones(1), 1 - h[:-1]]), 0)
        f = h * surv
        find_v = f @ ii + (1 - f.sum()) * MEMN
        rng = (ii - av + 1).clamp(0, 1) * (bv - ii).clamp(0, 1)                # a <= i < b
        sumr_v = rng @ mv
        with torch.no_grad():
            i0, j0 = int(torch.round(av).clamp(0, MEMN)), int(torch.round(bv).clamp(0, MEMN))
            perm = torch.arange(MEMN, device=dev)
            if i0 < j0: perm[i0:j0] = i0 + torch.sort(mv[i0:j0].detach(), stable=True).indices
        so_mv, so_mp = mv[perm], mp[perm]
        # op results
        g_min = (av <= bv).to(F64); g_max = (av >= bv).to(F64)
        safe = bv * bv + 1e-12
        with torch.no_grad():
            okb = bv.abs() >= 1e-6                                         # the fixed-point quantum
            q = torch.where(okb, torch.trunc(av / torch.where(okb, bv, torch.ones_like(bv))), torch.zeros_like(av)).clamp(-LIMV, LIMV)
        na, nb = nz(av), nz(bv)
        fv = torch.stack([Sv[pc], av + bv, av - bv, av * bv, av * bv / safe, av - bv * q,
                          g_min * av + (1 - g_min) * bv, g_max * av + (1 - g_max) * bv,
                          1 - nz(av - bv), (bv - av).clamp(0, 1), na * nb, na + nb - na * nb, 1 - na,
                          ld_v, bv, sw_v, find_v, sumr_v, torch.zeros_like(av), av, av])
        fp = torch.stack([Sp[pc], zT, zT, zT, zT, zT, g_min * ap + (1 - g_min) * bp, g_max * ap + (1 - g_max) * bp,
                          zT, zT, zT, zT, zT, ld_p, bp, sw_p, zT, zT, zT, ap, ap])
        fv = torch.nan_to_num(fv, nan=0.0, posinf=LIMV, neginf=-LIMV).clamp(-LIMV, LIMV)
        rv, rp = p @ fv, p @ fp
        e = torch.zeros(K, dtype=F64, device=dev); e[pc] = 1
        Sv = Sv * (1 - e) + rv * e; Sp = Sp * (1 - e)[:, None] + rp[None] * e[:, None]
        mv = mv + p[O['ST']] * (st_mv - mv) + p[O['SWAP']] * (sw_mv - mv) + p[O['SORT']] * (so_mv - mv)
        mp = mp + p[O['ST']] * (st_mp - mp) + p[O['SWAP']] * (sw_mp - mp) + p[O['SORT']] * (so_mp - mp)
        ov = ov + p[O['OUT']] * (av - ov); op_ = op_ + p[O['OUT']] * (ap - op_)
    st.mv, st.mp = mv, mp
    if st.n < NCALL:
        e = torch.zeros(NCALL, dtype=F64, device=dev); e[st.n] = 1
        st.rv = st.rv * (1 - e) + ov * e; st.rp = st.rp * (1 - e)[:, None] + op_[None] * e[:, None]
    st.n += 1
    return ov, op_


def onehot_program(slots, dev='cpu'):
    P = torch.zeros(K, NOPS, dtype=F64, device=dev); QA = torch.zeros(K, V.NSRC, dtype=F64, device=dev)
    QB = torch.zeros(K, V.NSRC, dtype=F64, device=dev)
    for k, (o, a, b) in enumerate(slots):
        P[k, o] = 1; QA[k, min(a, V.NSRC - 1)] = 1; QB[k, min(b, V.NSRC - 1)] = 1
    return P, QA, QB


def exact_words(data, T, dev='cpu'):
    """vm words (v * 10^6, pos) -> dv (M,), dp (M, T)"""
    dv = torch.zeros(M, dtype=F64, device=dev); dp = torch.zeros(M, T, dtype=F64, device=dev)
    for m, w in enumerate(data):
        if w == V.ERR: continue
        dv[m] = w[0] / V.SCALE
        if w[1] >= 0: dp[m, w[1]] = 1
    return dv, dp
