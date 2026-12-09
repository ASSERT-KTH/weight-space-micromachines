"""Native runtime for minic programs (loopcpu/minic.py): arr(n[, init]) -> a list of n words."""


def arr(n, init=None):
    if init is None: return [0] * n
    if isinstance(init, int): return [init] * n
    return list(init) + [0] * (n - len(init))
