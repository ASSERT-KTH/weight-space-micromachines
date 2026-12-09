"""Variable-width writer bank for the step-3c implant (progreader.py): writes P (1..5 digits) over a span of m tokens.

The write stands for the text  ` (` + P  (m = len P)  or  ` (` + ` the` * (m - len P - 1) + ` (` + P  (m > len P).
Per slot i (1 = the token before `)+`), ridge  [1, onehot(len P), masked digit one-hots of P]  ->  residual entering
block L, fitted (frozen host, closed form) on such text prompts with the progreader.PREFIX few-shot prefix; m drawn
uniformly from 3..MMAX, len P from 1..min(m, 4), P uniform among numbers of that length; slot i uses the prompts whose
span reaches it. Rows ordered as the slot net's blocks: block i-1 = slot i.
"""
import random
import torch
from lwv1 import load, collect, ridge
import progreader as pr


def fit_prompts(n_fit, seed, filler=" the", mmax=pr.MMAX):
    r = random.Random(seed); out = []
    for _ in range(n_fit):
        m = r.randint(3, mmax); k = r.randint(1, min(m, 4))
        P = r.randint(0 if k == 1 else 10 ** (k - 1), 10 ** k - 1); c = r.randint(10, 99)
        out.append((pr.PREFIX + f"Q: What is ({pr.oracle_inner(P, m, filler)})+{c}?\nA: ", m, P))
    return out


def fit_vbank(layers, n_fit=6000, seed=5, filler=" the", mmax=pr.MMAX):
    """mmax = pr.MMAX: the step-3c bank (unchanged); step 4 passes a longer mmax (slots 1..mmax)."""
    tok, _ = load()
    items = fit_prompts(n_fit, seed, filler, mmax)
    for p, m, P in items[:100]:                                    # the text is tokenized as the slots assume
        t = [tok.decode([i]) for i in tok(p, add_special_tokens=False).input_ids]
        cp = max(j for j, x in enumerate(t) if x == ")+")
        assert t[cp - m - 1] == " (" and [pr.slot_text(P, m, i, filler) for i in range(m, 0, -1)] == t[cp - m:cp], (t[cp - m - 2:cp + 1], m, P)
    t0 = [tok.decode([i]) for i in tok(items[0][0], add_special_tokens=False).input_ids]
    cp_fe = len(t0) - max(j for j, x in enumerate(t0) if x == ")+")
    H = collect([p for p, _, _ in items], layers, [cp_fe + i for i in range(1, mmax + 1)])
    X = torch.tensor([pr.features(P, 1) for _, _, P in items])
    span = torch.tensor([m for _, m, _ in items])
    ENC = {}
    for l in layers:
        ENC[l] = torch.stack([ridge(X[span >= i], H[l][span >= i, i - 1]) for i in range(1, mmax + 1)]).cpu()   # [mmax, FB, D]
    return ENC
